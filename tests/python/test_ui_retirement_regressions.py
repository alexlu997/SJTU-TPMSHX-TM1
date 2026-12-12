"""Exercise the repaired input/preview paths with isolated real Qt controls."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from tests.python.gui_worker_support import _wait_for
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QTableWidget, QTableWidgetItem
from matplotlib.figure import Figure


@pytest.fixture
def win(tmp_path, monkeypatch):
    from tm1.applications.gui.controllers import user_storage

    def directory(location, *parts):
        path = tmp_path.joinpath(location.name, *parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(user_storage, '_directory', directory)
    from tm1.applications.gui.ui.main_window import Main_Menu
    window = Main_Menu()
    yield window
    # Input rejection tests intentionally leave invalid drafts. Keep the real
    # save attempt, but discard those drafts only during fixture cleanup.
    with monkeypatch.context() as cleanup:
        cleanup.setattr(QMessageBox, 'warning',
                        lambda *args: QMessageBox.StandardButton.Discard)
        window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_real_fluid_builder_enables_each_supported_fluid(win):
    from tm1.applications.gui.ui.window_config import config_from_window
    for side in ('A', 'B'):
        combo = getattr(win, 'combo_fluid' + side)
        assert [combo.itemText(i) for i in range(combo.count())] == ['Air', 'Water', 'sCO₂', 'CO₂']
        for index, fluid in enumerate(('air', 'water', 'sco2', 'co2')):
            assert combo.model().item(index).isEnabled()
            combo.setCurrentIndex(index)
            assert getattr(config_from_window(win), 'fluid_' + side).type == fluid


@pytest.mark.parametrize('bad', ['', 'invalid', 'nan'])
def test_normal_compute_ignores_2d_drafts_and_checks_them_in_3d(win, monkeypatch, bad):
    from tm1.applications.gui.ui.window_config import config_from_window
    win.combo_dim.setCurrentIndex(0)
    names = ['le_Lz', 'le_Nz'] + [name for name in win.case_files.SESSION_LINE_EDITS if '_z_' in name]
    for name in names:
        field = getattr(win, name)
        field.setText(bad)
        field.setProperty('inpError', 'true')
    dialogs = []
    monkeypatch.setattr(QMessageBox, 'exec', lambda self: dialogs.append(self.text()))
    assert win.single_run.validate_inputs()
    cfg = config_from_window(win).validate()
    assert cfg.solver.Nz == 1 and cfg.geometry.Lz_m is None
    assert cfg.bc_A.in_z_ctr is None and cfg.bc_B.out_z_w is None
    assert [getattr(win, name).text() for name in names] == [bad] * len(names)
    assert not dialogs
    win.combo_dim.setCurrentIndex(1)
    assert not win.single_run.validate_inputs()
    assert dialogs
    with pytest.raises(ValueError, match='Lz|Nz'):
        config_from_window(win)


@pytest.mark.parametrize('side,unit,zero', [('A', 'K', '0'), ('B', 'C', '-273.15')])
def test_compute_shortcut_commits_focused_inlet(win, monkeypatch, side, unit, zero):
    from PySide6.QtGui import QKeySequence
    from PySide6.QtTest import QTest
    from tm1.applications.gui.ui.ui_builders import reveal_parameter

    at_grid = []
    def record_grid(config):
        at_grid.append(getattr(config, 'fluid_' + side).T_in_K)
        return False

    monkeypatch.setattr(win.single_run, 'preflight_grid', record_grid)
    monkeypatch.setattr(QMessageBox, 'exec', lambda box: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: QMessageBox.StandardButton.Ok)
    if unit == 'C':
        win._toggle_temp_unit()
    field = getattr(win, 'le_Tin' + side)
    win.show()
    win.activateWindow()
    reveal_parameter(win, field)
    QApplication.processEvents()
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, zero)
    assert QApplication.focusWidget() is field
    compute = QKeySequence('Ctrl+R')
    QTest.keySequence(field, compute)
    assert at_grid == []
    assert field.property('inpError') == 'true'
    assert 'Must be above 0 K' in field.toolTip()

    for enter in (False, True):
        field.selectAll()
        QTest.keyClicks(field, '0.05 K')
        if enter:
            QTest.keyClick(field, Qt.Key.Key_Return)
        QTest.keySequence(field, compute)
    assert len(at_grid) == 2
    assert at_grid[0] == at_grid[1] > 0


@pytest.mark.parametrize('side', ['A', 'B'])
@pytest.mark.parametrize('fluid,index,u,T,P', [
    ('air', 0, 20., 422., 192362.),
    ('water', 1, .1, 300., 2e5),
    ('sco2', 2, 2., 350., 12e6),
])
def test_autofill_dp_uses_selected_df_model(win, side, fluid, index, u, T, P):
    from tm1.physical_models.tpms_calc import compute
    from tm1.physical_models.df_surrogate.experimental_correction import apply_correction
    getattr(win, 'combo_fluid' + side).setCurrentIndex(index)
    getattr(win, 'combo_inlet_mode' + side).setCurrentIndex(0)
    win.combo_tpms.setCurrentText('Gyroid')
    win.le_Lcell.setText('7'); win.le_t.setText('.6'); win.le_ks.setText('16')
    for field, value in (('u', u), ('Tin', T), ('Pin', P)):
        getattr(win, 'le_' + field + side).setText(str(value))
    base = compute('Gyroid', 7., .6, u, T, P, 16., fluid_type=fluid)
    K, cF, _ = apply_correction('Gyroid', fluid, 7., .6, base['K_df'], base['cF_df'], u)
    corrected = base['mu'] * u / K + base['rho'] * cF * u**2
    for mode, expected in (('cfd_smooth', base['dP_per_L']), ('experimental', corrected)):
        win.combo_df_mode.setCurrentIndex(win.combo_df_mode.findData(mode))
        assert getattr(win, '_v_dPL' + side).text() == '—'
        win._auto_fill_fluid(side)
        _wait_for(lambda: getattr(win, '_v_dPL' + side).text() != '—')
        assert getattr(win, '_v_dPL' + side).text() == f'{expected:.1f}'
    assert corrected != pytest.approx(base['dP_per_L'])
    assert compute('Gyroid', 7., .6, u, T, P, 16., fluid_type=fluid)['dP_per_L'] == base['dP_per_L']


def test_zone_drag_matches_domain_size_and_neighbour_clamp():
    from tm1.applications.gui.ui.zone_editor import ZoneHandleManager
    table = QTableWidget(3, 4)
    for row, bounds in enumerate(((0., 50.), (50., 75.), (75., 100.))):
        for col, value in enumerate(bounds):
            table.setItem(row, col, QTableWidgetItem(str(value)))
    canvas = Figure().canvas
    window = SimpleNamespace(zone_table=table, chk_zones=SimpleNamespace(isChecked=lambda: True),
                             _zone_axis=lambda: 'y', canvas_layout=canvas, _draw_layout=lambda: None)
    manager = ZoneHandleManager(window)
    ax = canvas.figure.add_subplot()
    manager.draw_handles(ax, 182., 42.)
    manager._on_press(SimpleNamespace(inaxes=ax, ydata=21.))
    manager._on_motion(SimpleNamespace(ydata=22.))
    assert manager._drag_pending_pct == pytest.approx(100*22/42)
    np.testing.assert_allclose(manager._handles[0][1].get_offsets(), [[91., 22.]])
    manager._on_release(None)
    assert table.item(0, 1).text() == table.item(1, 0).text() == '52.4'
    manager.draw_handles(ax, 182., 42.)
    manager._on_press(SimpleNamespace(inaxes=ax, ydata=.524*42))
    manager._on_motion(SimpleNamespace(ydata=40.))
    np.testing.assert_allclose(manager._handles[0][1].get_offsets(), [[91., .74*42]])
    manager._on_release(None)
    assert table.item(0, 1).text() == table.item(1, 0).text() == '74.0'


@pytest.mark.parametrize('columns', [4, 6])
def test_zone_cell_validation_follows_actual_column_roles(win, columns):
    table = win.zone_table
    table.setColumnCount(columns)
    table.setRowCount(1)
    for col in range(columns):
        table.setItem(0, col, QTableWidgetItem('1'))
    role = Qt.ItemDataRole.UserRole + 1
    for col in range(columns - 2):
        table.item(0, col).setText('0')
        assert table.item(0, col).data(role) == 'false'
        table.item(0, col).setText('101')
        assert table.item(0, col).data(role) == 'true'
    for col in range(columns - 2, columns):
        table.item(0, col).setText('-1')
        assert table.item(0, col).data(role) == 'true'
        table.item(0, col).setText('.4')
        assert table.item(0, col).data(role) == 'false'


@pytest.mark.parametrize('direction', range(6))
def test_3d_layout_rectangles_follow_both_port_axes(direction, monkeypatch):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from tm1.applications.gui.ui.port_preview_3d import draw_layout_rect_3d
    from tm1.data_types.validator import cross_axes_for_dir
    fig = Figure()
    fig.canvas.wheelEvent = lambda event: None
    ax = fig.add_subplot(projection='3d')
    patches = []
    original = Poly3DCollection.__init__

    def capture(self, verts, *args, **kwargs):
        patches.append(np.asarray(verts[0]))
        original(self, verts, *args, **kwargs)

    monkeypatch.setattr(Poly3DCollection, '__init__', capture)
    cfg = dict(dir=direction, in_ctr=.021, in_w=.02, out_ctr=.025, out_w=.01,
               in_z_ctr=.021, in_z_w=.01, out_z_ctr=.015, out_z_w=.008)
    window = SimpleNamespace(_fluid_config=lambda side: cfg)
    draw_layout_rect_3d(window, ax, .182, .042, .042)
    normal = direction // 2
    cross = ['XYZ'.index(a) for a in cross_axes_for_dir(direction)]
    extent = [182., 42., 42.][normal]
    for end, bounds in enumerate(((11., 31., 16., 26.), (20., 30., 11., 19.))):
        vertices = patches[end]
        expected_face = extent if (direction % 2 == 1) != bool(end) else 0.
        np.testing.assert_allclose(vertices[:, normal], expected_face)
        np.testing.assert_allclose([vertices[:, cross[0]].min(), vertices[:, cross[0]].max(),
                                   vertices[:, cross[1]].min(), vertices[:, cross[1]].max()], bounds)


@pytest.mark.parametrize('cell', ['6', '5'])
def test_experimental_autofill_shows_the_gyroid_air_hx_pressure_gradient(win, monkeypatch, cell):
    from tm1.applications.gui.ui.model_queries import model_fields
    from tm1.applications.worker.query import tpms_point

    win.combo_tpms.setCurrentText('Gyroid')
    win.le_Lcell.setText(cell)
    win.le_t.setText('.4')
    win.combo_fluidA.setCurrentIndex(0)
    win.combo_inlet_modeA.setCurrentIndex(0)
    win.le_uA.setText('10')
    win.combo_df_mode.setCurrentIndex(win.combo_df_mode.findData('experimental'))
    point = tpms_point(**model_fields(win, 'A'), fluid='air', sco2_nu={}, co2_geometry=False, df_mode='experimental')
    errors = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: errors.append(args[-1]))
    win._auto_fill_fluid('A')
    _wait_for(lambda: errors or win._v_dPLA.text() != '—')
    assert not errors
    assert win._v_dPLA.text() == f"{point['dP_per_L_Pa_m']:.1f}"


@pytest.mark.parametrize('cell,wall,speed', [('7', '.6', '.001'), ('6', '.4', '2')])
def test_experimental_autofill_rejects_unsupported_inlet_without_stale_preview(win, monkeypatch, cell, wall, speed):
    win.combo_tpms.setCurrentText('Gyroid')
    win.le_Lcell.setText(cell)
    win.le_t.setText(wall)
    win.combo_fluidA.setCurrentIndex(0)
    win.combo_inlet_modeA.setCurrentIndex(0)
    win.le_uA.setText(speed)
    win.combo_df_mode.setCurrentIndex(win.combo_df_mode.findData('cfd_smooth'))
    win._auto_fill_fluid('A')
    _wait_for(lambda: win._v_dPLA.text() != '—')
    win.combo_df_mode.setCurrentIndex(win.combo_df_mode.findData('experimental'))
    errors = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: errors.append(args[-1]))
    win._auto_fill_fluid('A')
    _wait_for(lambda: errors)
    assert len(errors) == 1 and 'requires' in errors[0] and 'm/s' in errors[0]
    assert win._v_dPLA.text() == '—'


@pytest.mark.parametrize('side', ['A', 'B'])
@pytest.mark.parametrize('partial_end', ['in', 'out'])
@pytest.mark.parametrize('hidden', [False, True])
def test_real_port_reader_preserves_each_end_and_matches_preview(win, side, partial_end, hidden):
    from tm1.applications.gui.ui.window_config import config_from_window
    win.combo_dim.setCurrentIndex(1)
    win.le_Nz.setText('20')
    for end in ('in', 'out'):
        for field, value in (('ctr', '.021'), ('w', '.008')):
            widget = getattr(win, f'le_pipe{side}_{end}_z_{field}')
            widget.setText(value if end == partial_end else '')
            widget.setHidden(hidden)
    cfg = config_from_window(win, strict=True).validate()
    bc = getattr(cfg, f'bc_{side}')
    preview = win._fluid_config(side)
    for end in ('in', 'out'):
        for field, value in (('ctr', .021), ('w', .008)):
            key = f'{end}_z_{field}'
            expected = value if end == partial_end else None
            assert getattr(bc, key) == expected
            assert preview.get(key) == expected


@pytest.mark.parametrize('side', ['A', 'B'])
@pytest.mark.parametrize('end', ['in', 'out'])
@pytest.mark.parametrize('missing', ['ctr', 'w'])
def test_real_port_reader_rejects_half_pair_and_ignores_2d_draft(win, side, end, missing):
    from tm1.applications.gui.ui.window_config import config_from_window
    win.combo_dim.setCurrentIndex(1)
    win.le_Nz.setText('20')
    for field, value in (('ctr', '.021'), ('w', '.008')):
        getattr(win, f'le_pipe{side}_{end}_z_{field}').setText(value)
    widget = getattr(win, f'le_pipe{side}_{end}_z_{missing}')
    widget.clear()
    with pytest.raises(ValueError, match='must be set together'):
        config_from_window(win, strict=True)
    with pytest.raises(ValueError, match='must be set together'):
        win._fluid_config(side)
    win.combo_dim.setCurrentIndex(0)
    bc = getattr(config_from_window(win, strict=True), f'bc_{side}')
    assert bc.in_z_ctr is None and bc.out_z_w is None
    assert not any('_z_' in key for key in win._fluid_config(side))
    assert widget.text() == ''


@pytest.mark.parametrize(('invalid', 'valid'), [('A', 'B'), ('B', 'A')])
def test_2d_layout_draws_only_the_valid_side_ports(win, invalid, valid):
    from tm1.applications.gui.ui.window_config import config_from_window

    win.combo_dim.setCurrentIndex(0)
    win.chk_zones.setChecked(False)
    getattr(win, f'combo_dir{valid}').setCurrentIndex(0)
    for end, center, width in [('in', '.014', '.008'), ('out', '.022', '.010')]:
        getattr(win, f'le_pipe{valid}_{end}_ctr').setText(center)
        getattr(win, f'le_pipe{valid}_{end}_w').setText(width)
    getattr(win, f'le_pipe{invalid}_out_w').setText('invalid')

    win._draw_layout()
    ax = win.canvas_layout.axes[0][0]
    labels = {text.get_text() for text in ax.texts if text.get_text()}
    assert labels == {f'{valid} 入口', f'{valid} 出口'}
    spans = [(patch.get_y(), patch.get_height()) for patch in ax.patches if patch.get_fill()]
    np.testing.assert_allclose(spans, [(10., 8.), (17., 10.)])
    with pytest.raises(ValueError, match=f'Pipe {invalid} out_w'):
        config_from_window(win, strict=True)


@pytest.mark.parametrize('side', ['A', 'B'])
def test_3d_layout_omits_invalid_port_instead_of_drawing_full_face(win, side):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from tm1.applications.gui.ui.port_preview_3d import draw_layout_rect_3d
    win.combo_dim.setCurrentIndex(1)
    getattr(win, f'le_pipe{side}_out_z_ctr').setText('.021')
    getattr(win, f'le_pipe{side}_out_z_w').clear()
    fig = Figure()
    fig.canvas.wheelEvent = lambda event: None
    ax = fig.add_subplot(projection='3d')
    draw_layout_rect_3d(win, ax, .182, .042, .042)
    # Only the other fluid contributes its inlet and outlet face patches.
    assert sum(isinstance(artist, Poly3DCollection) for artist in ax.collections) == 2
    labels = [text.get_text() for text in ax.texts]
    assert f'Inlet_{side}' not in labels and f'Outlet_{side}' not in labels
    assert f'Fluid {side} skipped' in win.dialogs.last_notice


@pytest.fixture
def blank_spans(win, monkeypatch):
    win.combo_dim.setCurrentIndex(1)
    win.combo_grid.setCurrentIndex(win.combo_grid.findData(False))
    for axis, count in (('x', '20'), ('y', '22'), ('z', '24')):
        getattr(win, 'le_N' + axis).setText(count)
    for side in ('A', 'B'):
        for end in ('in', 'out'):
            for field in ('ctr', 'w'):
                getattr(win, f'le_pipe{side}_{end}_z_{field}').setText('  ')
    dialogs, starts = [], []
    monkeypatch.setattr(QMessageBox, 'exec', lambda dialog: dialogs.append(dialog.text()))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: dialogs.append(args[-1]))
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: None)
    from tm1.data_types.compute_config import ComputeConfig
    def submit(key, route, args, cpu_limit):
        starts.append(ComputeConfig.from_dict(args['config']))
        win.worker_link.job_event.emit(key, dict(job_id=key, type='state', data={'state': 'cancelled'}))
    monkeypatch.setattr(win.worker_link, 'submit_job', submit)
    return win, dialogs, starts


@pytest.mark.parametrize('partial', [None, ('A', 'in'), ('A', 'out'), ('B', 'in'), ('B', 'out')])
def test_blank_second_spans_reach_real_compute_dispatch(blank_spans, partial):
    win, dialogs, starts = blank_spans
    if partial is not None:
        side, end = partial
        getattr(win, f'le_pipe{side}_{end}_z_ctr').setText('.021')
        getattr(win, f'le_pipe{side}_{end}_z_w').setText('.02')
    win.single_run.submit()
    _wait_for(lambda: starts or dialogs)
    assert not dialogs
    assert len(starts) == 1
    cfg = starts[0].validate()
    for side in ('A', 'B'):
        for end in ('in', 'out'):
            bc = getattr(cfg, 'bc_' + side)
            assert getattr(bc, end + '_z_ctr') == (.021 if partial == (side, end) else None)
            assert getattr(bc, end + '_z_w') == (.02 if partial == (side, end) else None)


@pytest.mark.parametrize('side,end,missing', [
    (side, end, field) for side in ('A', 'B') for end in ('in', 'out') for field in ('ctr', 'w')
])
def test_half_second_span_stops_real_compute_dispatch(blank_spans, side, end, missing):
    win, dialogs, starts = blank_spans
    for field, value in (('ctr', '.021'), ('w', '.02')):
        getattr(win, f'le_pipe{side}_{end}_z_{field}').setText('' if field == missing else value)
    win.single_run.submit()
    _wait_for(lambda: starts or dialogs)
    assert not starts
    assert len(dialogs) == 1
    assert '1 个无效输入' in dialogs[0]
    assert f'le_pipe{side}_{end}_z_{missing}' in dialogs[0]


@pytest.mark.parametrize('bad,message', [
    ('invalid', 'Invalid input in: Pipe A in_z_w'), ('nan', 'Invalid input in: Pipe A in_z_w'),
    ('inf', 'Invalid input in: Pipe A in_z_w'), ('-inf', 'Invalid input in: Pipe A in_z_w'),
    ('0', 'covers 0 cells'), ('-.01', 'covers 0 cells'), ('.1', 'exceeds z domain'),
])
def test_invalid_second_span_stops_real_compute_dispatch(blank_spans, bad, message):
    win, dialogs, starts = blank_spans
    win.le_pipeA_in_z_ctr.setText('.021')
    win.le_pipeA_in_z_w.setText(bad)
    win.single_run.submit()
    _wait_for(lambda: starts or dialogs)
    assert not starts
    assert len(dialogs) == 1
    assert message in dialogs[0]


@pytest.mark.parametrize('mode', ['velocity', 'mass_flow'])
def test_badges_count_only_active_required_fields(blank_spans, mode):
    from tm1.applications.gui.ui.ui_builders import refresh_group_badges
    win, _, _ = blank_spans
    for side in ('A', 'B'):
        combo = getattr(win, 'combo_inlet_mode' + side)
        combo.setCurrentIndex(combo.findData(mode))
        getattr(win, 'le_mass_flow' + side).setText('.01' if mode == 'mass_flow' else '')
        getattr(win, 'le_u' + side).setText('' if mode == 'mass_flow' else '5')
    refresh_group_badges(win)
    assert all(count == 0 for count in win._group_badge_counts.values())
    active = win.le_mass_flowA if mode == 'mass_flow' else win.le_uA
    active.clear()
    win.le_Nx.clear()
    win.le_pipeB_out_z_ctr.setText('.021')
    refresh_group_badges(win)
    assert win._group_badge_counts['fluid_a'] == 1
    assert win._group_badge_counts['grid_rect'] == 1
    assert win._group_badge_counts['pipe_b'] == 1


@pytest.mark.parametrize('side', ['A', 'B'])
def test_inlet_mode_changes_refresh_badges(blank_spans, side):
    from time import monotonic
    from PySide6.QtTest import QTest
    win, dialogs, _ = blank_spans
    band_key = f'fluid_{side.lower()}'
    mode = getattr(win, 'combo_inlet_mode' + side)
    mode.setCurrentIndex(mode.findData('velocity'))
    getattr(win, 'le_mass_flow' + side).clear()
    # Drain construction timers before testing mode-change signals.
    QTest.qWait(200)
    assert win._group_badge_counts[band_key] == 0
    for combo, index, expected in (
            (mode, mode.findData('mass_flow'), 1),
            (win.combo_dim, 0, 0), (win.combo_dim, 1, 1),
            (mode, mode.findData('velocity'), 0)):
        combo.setCurrentIndex(index)
        deadline = monotonic() + 2
        while win._group_badge_counts[band_key] != expected and monotonic() < deadline:
            QApplication.processEvents()
        assert win._group_badge_counts[band_key] == expected
        assert win.single_run.validate_inputs() is (expected == 0)
        if expected:
            assert f'le_mass_flow{side}' in dialogs[-1]


def test_blank_second_spans_recover_and_round_trip(blank_spans, monkeypatch):
    from tm1.applications.gui.ui.ui_builders import refresh_group_badges
    from tm1.applications.gui.ui.window_config import config_from_window
    win, dialogs, starts = blank_spans
    win.le_pipeA_in_z_w.setText('invalid')
    win.le_pipeA_in_z_w.editingFinished.emit()
    win.single_run.submit()
    assert dialogs and not starts
    dialogs.clear()
    win.le_pipeA_in_z_w.clear()
    win.le_pipeA_in_z_w.editingFinished.emit()
    QApplication.processEvents()
    refresh_group_badges(win)
    assert win._group_badge_counts['pipe_a'] == 0
    before = asdict(config_from_window(win, strict=True).validate())
    saved = {}
    monkeypatch.setattr(win.case_files.store, 'save_session', lambda payload, workspace: saved.update(payload) or True)
    assert win.case_files.save_session()
    win._apply_shanghai_defaults()
    monkeypatch.setattr(win.case_files.store, 'load_session', lambda workspace: saved)
    win.case_files.restore_session()
    assert asdict(config_from_window(win, strict=True).validate()) == before
    win.single_run.submit()
    _wait_for(lambda: starts or dialogs)
    assert len(starts) == 1 and not dialogs
