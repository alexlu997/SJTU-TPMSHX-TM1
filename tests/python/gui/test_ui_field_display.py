import os
from types import SimpleNamespace
import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from PySide6.QtWidgets import QApplication

from tests.python.support.gui_workbench_support import win as win, _result
from tm1.applications.gui.ui.plotting.plot_2d_results import ensure_result_plot, redraw_result_fields
from tm1.applications.gui.ui.theme.theme import resolve_cmap, set_cmap
from tm1.applications.gui.ui.vis3d.constants import field_color_limits, field_tick_format

def _clim(arrays, sync_temp=False, shared_pres=False):
    from tm1.applications.gui.ui.vis3d.panel import ThreeDVisPanel
    return ThreeDVisPanel._build_global_clim(
        SimpleNamespace(_arrays=arrays, _sync_temp_scale=sync_temp, _shared_pressure_scale=shared_pres))

def test_thread_editor_has_room_for_automatic_and_explicit_values(win):
    win.combo_dim.setCurrentIndex(1)
    win._select_param_page(2)
    QApplication.processEvents()
    spin = win.spin_cpu_cores
    for value in (0, 1, os.cpu_count() or 1):
        spin.setValue(value)
        QApplication.processEvents()
        editor = spin.lineEdit()
        assert editor.width() >= editor.fontMetrics().horizontalAdvance(spin.text()) + 4
        assert spin.text() == ('自动' if value == 0 else str(value)) and win.run_control.cpu_threads == (value or None)

def test_preview_drag_starts_in_canvas_margin_and_survives_redraw(win):
    win.combo_dim.setCurrentIndex(1)
    for _ in range(2):
        win._draw_layout()
        QApplication.processEvents()
        canvas = win.canvas_layout
        canvas.draw()
        axes = canvas.axes[0][0]
        before = (axes.elev, axes.azim, axes.roll)
        x, y = canvas.figure.bbox.width - 10, canvas.figure.bbox.height / 2
        assert not axes.bbox.contains(x, y)
        for kind, px, py in (('button_press_event', x, y), ('motion_notify_event', x - 60, y + 20), ('button_release_event', x - 60, y + 20)):
            MouseEvent(kind, canvas, px, py, button=1)._process()
        assert (axes.elev, axes.azim, axes.roll) != before
    win.combo_dim.setCurrentIndex(0)
    win._draw_layout()
    assert win.canvas_layout._preview_axes is None

@pytest.mark.parametrize('mode', ['2d', '3d'])
@pytest.mark.parametrize('field', ['vel', 'pres'])
def test_speed_scales_stay_separate_and_pressure_can_share_across_slices(win, mode, field):
    result = _result(mode)
    f = result.fields
    f['ucA'][:], f['vcA'][:], f['vcB'][:] = 20., 0., 0.
    f['ucB'][:] = np.linspace(.10, .35, f['ucB'].size).reshape(f['ucB'].shape)
    if mode == '3d':
        f['wcA'][:] = f['wcB'][:] = 0.
    f['vmag_A'][:], f['vmag_B'][:] = np.abs(f['ucA']), np.abs(f['ucB'])
    original = {k: v.copy() for k, v in f.items() if isinstance(v, np.ndarray)}
    win.results.publish(result)
    win._field_phase, win.workbench.active_tab = 1, field
    assert win.chk_shared_pressure_scale.isChecked() and ensure_result_plot(win, field)
    if mode == '3d':
        assert win._slice_index == f['Ta'].shape[2] // 2
        win.workbench.rendered_slices = True
    win.workbench.switch_tab(field)
    assert win.btn_colormap.isVisibleTo(win) and win.chk_shared_pressure_scale.isChecked()
    independent = (.10, .35) if field == 'vel' else (float(f['P_fB'].min() / 1000.), float(f['P_fB'].max() / 1000.))
    enabled_limits = independent if field == 'vel' else (
        float(min(f['P_fA'].min(), f['P_fB'].min()) / 1000.), float(max(f['P_fA'].max(), f['P_fB'].max()) / 1000.))
    canvas, expected_cmap = getattr(win, 'canvas_' + field), resolve_cmap('vmag_B' if field == 'vel' else 'P_fB')
    assert expected_cmap == 'viridis'
    for enabled, limits in ((True, enabled_limits), (False, independent)):
        win.chk_shared_pressure_scale.setChecked(enabled)
        assert canvas.axes[0][0].collections[0].get_clim() == limits
        for index in ((0, 2) if mode == '3d' else (0,)):
            win._slice_index = index
            redraw_result_fields(win)
            artist = canvas.axes[0][0].collections[0]
            assert artist.get_clim() == limits and artist.get_cmap().name == expected_cmap
            assert len(artist.levels) == (257 if mode == '3d' else 129) and canvas.fig.axes[-1].get_ylim() == limits
            np.testing.assert_allclose(canvas.fig.axes[-1].get_yticks()[[0, -1]], limits)
    for k, v in original.items():
        np.testing.assert_array_equal(f[k], v)

def test_volume_scale_keeps_weak_fields_visible_and_uses_original_cells():
    limits = _clim({'vmag': np.array([19., 21.]), 'vmag_B': np.array([.1, .3]),
                    'P_kPa': np.array([120., 121.]), 'P_B_kPa': np.array([100., 100.001])})
    assert limits['vmag_B'] == (.1, .3) and limits['P_B_kPa'] == (100., 100.001)
    fmt = field_tick_format(limits['P_B_kPa'])
    assert len({fmt % v for v in np.linspace(*limits['P_B_kPa'], 5)}) == 5 and field_color_limits([np.zeros(3)])[0][1] > 0

def test_volume_speed_scales_stay_separate_when_ranges_overlap():
    arrays = {'vmag': np.array([19., 21.]), 'vmag_B': np.array([18., 22.])}
    assert _clim(arrays, True, True) == {'vmag': (19., 21.), 'vmag_B': (18., 22.)}
    assert all(resolve_cmap(k) == 'viridis' for k in arrays)

@pytest.mark.parametrize('group,expected_cmap', [(('Ta', 'Tb', 'Ts'), 'coolwarm'), (('P_kPa', 'P_B_kPa'), 'viridis')])
@pytest.mark.parametrize('shared', [False, True])
def test_volume_scale_honors_explicit_shared_scale_toggles(group, expected_cmap, shared):
    arrays = {k: np.array([100. + 30. * (i == 0), 102. + 90. * (i == 0)]) for i, k in enumerate(group)}
    limits = _clim(arrays, shared, shared)
    assert limits[group[0]] == ((100., 192.) if shared else (130., 192.))
    assert all(limits[k] == ((100., 192.) if shared else (100., 102.)) for k in group[1:])
    assert all(resolve_cmap(k) == expected_cmap for k in group)

@pytest.mark.parametrize('mode', ['2d', '3d'])
@pytest.mark.parametrize('field,value,spec_key,unit', [
    ('temp', 300., 'Ta', 'K'), ('vel', 1., 'vmag_A', 'K'), ('pres', 100000., 'P_fA', 'K'), ('temp', 300.155, 'Ta', 'C'),
])
def test_nearly_uniform_fields_still_render(win, mode, field, value, spec_key, unit):
    result = _result(mode)
    for k in {'temp': ('Ta', 'Tb', 'Ts'), 'vel': ('ucA', 'ucB', 'vmag_A', 'vmag_B'), 'pres': ('P_fA', 'P_fB')}[field]:
        result.fields[k][:] = value
        if unit == 'K':
            result.fields[k].flat[0] = np.nextafter(value, np.inf)
    if field == 'vel':
        for k in ('vcA', 'vcB', 'wcA', 'wcB'):
            if k in result.fields:
                result.fields[k][:] = 0.
    win.results.publish(result)
    win._temp_unit, win._field_phase = unit, 0
    assert ensure_result_plot(win, field)
    contour = getattr(win, 'canvas_' + field).axes[0][0].collections[0]
    assert contour.get_cmap().name == resolve_cmap(spec_key)
    if mode == '3d':
        assert len(contour.levels) == 257
    assert np.all(np.diff(contour.levels) > 0) and contour.get_clim()[1] > contour.get_clim()[0]
    assert any(len(p.vertices) for p in contour.get_paths())

@pytest.mark.parametrize('mode', ['2d', '3d'])
@pytest.mark.parametrize('unit', ['K', 'C'])
def test_shared_temperature_levels_and_ticks_stay_fixed_across_phases_and_slices(win, mode, unit):
    result = _result(mode)
    fields = result.fields
    for k, low, high in (('Ta', 400., 500.), ('Tb', 300., 320.), ('Ts', 330., 390.)):
        fields[k][:] = np.linspace(low, high, fields[k].size).reshape(fields[k].shape)
    win.results.publish(result)
    win._temp_unit, win.workbench.active_tab = unit, 'temp'
    win.chk_sync_colorbar_T.setChecked(True)
    offset = 273.15 if unit == 'C' else 0.
    expected = np.linspace(300. - offset, 500. - offset, 257 if mode == '3d' else 129)
    for phase in range(3):
        win._field_phase = phase
        for index in ((0, 2) if mode == '3d' else (0,)):
            win._slice_result_id, win._slice_index = id(win.cache.get_result(mode)), index
            redraw_result_fields(win)
            contour = win.canvas_temp.axes[0][0].collections[0]
            np.testing.assert_array_equal(contour.levels, expected)
            np.testing.assert_allclose(win.canvas_temp.fig.axes[-1].get_yticks(), np.linspace(expected[0], expected[-1], 5))
            assert contour.get_clim() == (expected[0], expected[-1])
            src = fields[('Ta', 'Tb', 'Ts')[phase]]
            np.testing.assert_array_equal(win.canvas_temp._hover_data['fields'][0], (src[:, :, index] if mode == '3d' else src) - offset)

def test_2d_speed_uses_original_components_even_with_historical_display_copies(win):
    result = _result('2d')
    for k in ('ucA', 'vcA', 'ucB', 'vcB'):
        result.fields[k + '_disp'] = np.zeros_like(result.fields[k])
    win.results.publish(result)
    win._field_phase = 0
    assert ensure_result_plot(win, 'vel')
    expected = np.hypot(result.fields['ucA'], result.fields['vcA'])
    np.testing.assert_allclose(win.canvas_vel._hover_data['fields'][0], expected)
    artist = win.canvas_vel.axes[0][0].collections[0]
    assert win.canvas_vel._hover_data['names'] == ['|u_A|']
    assert artist.get_clim() == field_color_limits([expected])[0] and artist.get_cmap().name == 'viridis'

@pytest.mark.parametrize('mode', ['2d', '3d'])
def test_runtime_colormap_override_updates_selected_quantity_only(win, mode):
    win.results.publish(_result(mode))
    win._field_phase = 0
    try:
        for override, tab, expected in (('cividis', 'temp', 'cividis'), ('cividis', 'pres', 'viridis'), (None, 'temp', 'coolwarm')):
            set_cmap('temperature', override)
            win.workbench.active_tab = tab
            redraw_result_fields(win)
            assert getattr(win, 'canvas_' + tab).axes[0][0].collections[0].get_cmap().name == expected
    finally:
        set_cmap('temperature', None)

@pytest.mark.parametrize('passed,reason', [(None, '物理台账未核实'), (False, '物理台账未通过')])
def test_physical_claim_reason_uses_recorded_gate(passed, reason):
    from tm1.applications.gui.ui.theme.fmt import claim_reasons
    assert claim_reasons({'design': {'reasons': ['physical'], 'gates': {'physical': passed}}, 'ranges': []}) == [reason]

def test_qualification_reason_preserves_rejection_and_distinguishes_nu_inputs(win):
    from tm1.applications.gui.ui.theme.fmt import claim_reasons
    from tm1.postprocess.claims import claim_fields
    from tests.python.postprocess.test_applicability import sample
    gates = dict.fromkeys(('execution', 'convergence', 'physical', 'applicability', 'metrics', 'model_scope', 'full_solve'), True)
    def _qual(d_status, elig, o_status, ok, reasons, checks, app_status=None):
        app = {'passed': ok, 'checks': checks, **({'status': app_status} if app_status is not None else {})}
        return {'definition': 'result_qualification_v1', 'applicability': app,
                'design': {'status': d_status, 'eligible': elig, 'requirements': {**gates, 'applicability': elig}, 'reasons': reasons},
                'optimization': {'status': o_status, 'passed': ok, 'reasons': reasons, 'deferred': []}}
    _chk = lambda ok, st, side, src, grp='final': {'passed': ok, 'status': st, 'side': side, 'source': src, 'quantity': 'Re', 'group': grp}
    _ev = lambda item: {'version': 'applicability_evidence_v1', 'inlet_recorded': True, 'inlet': [], 'final': [item], 'required': [], 'scope_notes': []}

    q = _qual('rejected', False, 'failed', False, ['applicability'], [_chk(False, 'outside_limit', 'B', [k, 'water', 'Gyroid']) for k in ('nu_raw', 'nu')])
    assert claim_reasons(claim_fields('run', q)) == ['B 侧 Nu（原始输入） 水 Gyroid Re 超范围', 'B 侧 Nu（计算输入） 水 Gyroid Re 超范围']
    assert q['design']['status'] == 'rejected'
    result = _result('3d')
    result.metadata['qualification'] = q
    win.results.publish(result); win.results.refresh_summary()
    label = win._sb_labels['design']
    assert label.text() == '未通过 ⚠' and win._sb_labels['design_reason'].text() == 'B 侧 Nu（原始输入） 水 Gyroid Re 超范围'
    assert 'Nu（计算输入）' in label.toolTip() and win.results.summary()['claims']['design']['status'] == 'rejected'

    margin_sample = {**sample(95.0, 200.0, bounds=(100.0, 200.0), size=2), 'side': 'A', 'source': ('nu', 'air', 'Gyroid'), 'quantity': 'Re', 'unit': '-'}
    margin_result = _result('2d')
    margin_result.metadata['qualification'] = _qual('eligible', True, 'passed', True, [], [_chk(True, 'within_margin', 'A', ['nu', 'air', 'Gyroid'])])
    margin_result.metadata['applicability_evidence'] = _ev(margin_sample)
    win.results.publish(margin_result); win.results.refresh_summary()
    assert win.results.summary()['claims']['extrapolated'] is True
    assert (win._sb_labels['design'].text(), win._sb_labels['extrap'].text(), win._lbl_check_summary.text()) == ('通过 ✓', '裕度内外推 ⚠', '全部通过')
    assert '适用范围：通过（裕度内外推）' in win.results.diagnostic_text()
    assert win.readout_strip.notice().title == '外推提示' and '裕度内外推' in win.readout_strip.notice().detail

    unverified_q = _qual('unverified', None, 'unverified', None, ['applicability'],
                         [_chk(True, 'within_original', 'A', ['nu', 'air', 'Gyroid'], 'inlet')], app_status='unverified')
    assert claim_reasons(claim_fields('run', unverified_q)) == ['关联式适用范围未核实']

    invalid_sample = {**sample(100.0, 200.0, bounds=(100.0, 200.0), size=2), 'side': 'A', 'source': ('nu', 'air', 'Gyroid'), 'quantity': 'Re', 'unit': '-', 'nonfinite': 1}
    invalid_q = _qual('rejected', False, 'failed', False, ['applicability'], [_chk(False, 'invalid', 'A', ['nu', 'air', 'Gyroid'])], app_status='failed')
    assert claim_reasons(claim_fields('run', invalid_q, applicability_evidence=_ev(invalid_sample))) == [
        'A 侧 Nu（计算输入） 空气 Gyroid Re 样本无效（实际 100–200；允许 90–220）']
