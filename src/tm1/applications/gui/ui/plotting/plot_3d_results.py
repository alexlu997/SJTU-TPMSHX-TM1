from __future__ import annotations
import traceback
import numpy as np
from matplotlib.ticker import ScalarFormatter
from tm1.applications.gui.ui.theme.theme import get_theme as _get_theme, resolve_cmap
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.data_types.validator import kelvin_to_display
from tm1.postprocess.result_display import RESULT_FIELD_SPECS, extrapolation_watermark
from tm1.run_control.logutil import get_logger
from tm1.applications.gui.ui.plotting.matplotlib_canvas import style_colorbar
from tm1.applications.gui.ui.plotting.plot_2d_results import _apply_watermark, _set_hover, _temp_color_limits
from tm1.applications.gui.ui.vis3d.constants import field_color_limits

_log = get_logger(__name__)
_PANEL_TO_CANONICAL_3D = {
    'Ta': 'Ta', 'Tb': 'Tb', 'Ts': 'Ts', 'vmag': 'vmag_A', 'vmag_B': 'vmag_B',
    'P_kPa': 'P_fA', 'P_B_kPa': 'P_fB', 'L_mm': 'L_mm', 't_mm': 't_mm',
}
_FLUID_B_PANEL_KEYS = frozenset({'Tb', 'vmag_B', 'P_B_kPa'})

def _has_field_3d(window, f, key) -> bool:
    return f.get(key) is not None or window.cache.has_field(key, '3d')

def _field_3d(window, f, key):
    return f[key] if f.get(key) is not None else window.cache.read_field(key, '3d')

def finalize_plots_3d(window) -> bool:
    if (res := window.cache.get_result('3d')) is None:
        _log.warning("[3D vis] no cached 3D result — solver produced no stashed ComputeResult; nothing to visualise.")
        return False
    f = res.fields
    if (sk := getattr(window, '_3d_skeleton', None)) is not None:
        try: sk.stop()
        except Exception: pass
    if (panel := getattr(window, 'canvas_3d', None)) is None:
        window.workbench.create_volume_panel(); panel = window.canvas_3d
    if panel is None:
        _log.warning("[3D vis] Cannot display the volume: %s", window.workbench.import_error); return False
    try:
        p_scale, dirs = RESULT_FIELD_SPECS['P_fA'].display_scale, ('+x', '-x', '+y', '-y', '+z', '-z')
        dir_b = f.get('dir_B')
        has_b = dir_b is not None
        panel.set_scale_sharing(sync_temp=window.chk_sync_colorbar_T.isChecked(),
                                shared_pressure=window.chk_shared_pressure_scale.isChecked())
        common = dict(dx=f['dx'], dy=f['dy'], dz=f['dz'], flow_dir=dirs[int(f.get('dir_A', 0)) % 6],
                      flow_dir_B=dirs[int(dir_b) % 6] if has_b else None, ports_A=f.get('ports_A'), ports_B=f.get('ports_B'))
        if (rfile := window.cache.result_file('3d')) is not None:
            from tm1.applications.gui.controllers.result_field_loader import read_saved_display_field
            bid, avail = window.cache.source_result_id('3d'), window.cache.available_fields('3d')
            avail_panel = tuple(pk for pk, ck in _PANEL_TO_CANONICAL_3D.items() if ck in avail and (has_b or pk not in _FLUID_B_PANEL_KEYS))
            panel.set_field_source(
                available_fields=avail_panel,
                field_loader=lambda pk, _f=rfile, _id=bid: np.ascontiguousarray(read_saved_display_field(_f, pk, mode='3d', expected_result_id=_id)),
                **common,
            )
        else:
            p_b = np.ascontiguousarray(reject_boolean(f['P_fB']) * p_scale) if f.get('P_fB') is not None else None
            panel.set_fields(Ta=f['Ta'], Tb=f.get('Tb') if has_b else None, Ts=f.get('Ts'),
                             vmag=f['vmag_A'], vmag_B=f.get('vmag_B') if has_b else None,
                             P_kPa=np.ascontiguousarray(reject_boolean(f['P_fA']) * p_scale),
                             P_B_kPa=p_b if has_b else None, L_mm=f['L_mm'], t_mm=f.get('t_mm'), **common)
        panel.set_lattice_geometry(res.metadata['tpms'], res.metadata['delta_levelset'], res.metadata['source_result_id'])
        try: panel.set_watermark(extrapolation_watermark(res.metadata, res.extrap_reasons, multiline=True) or None)
        except Exception: pass
    except Exception as e:
        traceback.print_exc(); _log.warning(f"[3D vis] set_fields failed: {e}"); return False
    return True

def _render_2d_slices_from_3d(window, res, field=None):
    f = res.fields
    dx, dy, dz = f['dx'], f['dy'], np.asarray(f['dz'])
    Nx, Ny, Nz = len(dx), len(dy), len(dz)
    if getattr(window, '_slice_result_id', None) != id(res):
        window._slice_result_id, window._slice_index = id(res), Nz // 2
    k_mid = int(np.clip(getattr(window, '_slice_index', Nz // 2), 0, Nz - 1))
    z_info = f'z = {float((np.cumsum(dz) - dz / 2)[k_mid] * 1000):.2f} mm ({k_mid + 1}/{Nz})'
    if (slider := getattr(window, '_slice_slider', None)) is not None:
        slider.blockSignals(True); slider.setRange(0, Nz - 1); slider.setValue(k_mid); slider.blockSignals(False)
        window._slice_label.setText(z_info)

    phase, u_key = getattr(window, '_field_phase', None), getattr(window, '_temp_unit', 'K')
    unit = '°C' if u_key == 'C' else 'K'
    xc, yc = (np.cumsum(dx) - dx / 2) * 1000.0, (np.cumsum(dy) - dy / 2) * 1000.0
    has_B = _has_field_3d(window, f, 'P_fB')

    for key in ('temp', 'pres', 'vel'):
        if (field is not None and field != key) or (canvas := getattr(window, f'canvas_{key}', None)) is None:
            continue
        try:
            if key == 'temp':
                ctrl = getattr(window, 'chk_sync_colorbar_T', None)
                sync = ctrl is None or ctrl.isChecked()
                needed = (0, 1, 2) if (sync or phase is None) else ((2,) if phase == 2 else (0, 1))
                t_keys = ('Ta', 'Tb', 'Ts')
                loaded = {i: _field_3d(window, f, t_keys[i]) for i in needed}
                lim_map = _temp_color_limits(loaded, needed, sync, 'C' if unit == '°C' else 'K')
                slices = [loaded[i][:, :, k_mid] if i in loaded else None for i in range(3)]
                _plot_3d_temperature(canvas, *slices, xc, yc, z_info, phase=phase, unit=unit, sync=sync,
                                     color_limits=[lim_map.get(i) for i in range(3)])
                indices = list(range(3)) if phase is None else [phase]
                h_fields = [kelvin_to_display(slices[i], 'C') if unit == '°C' else slices[i] for i in indices]
                h_names, f_unit, f_fmt = [RESULT_FIELD_SPECS[t_keys[i]].symbol for i in indices], unit, '.2f'
            else:
                is_p = key == 'pres'
                skeys = ('P_fA', 'P_fB') if is_p else ('vmag_A', 'vmag_B')
                specs = [RESULT_FIELD_SPECS[k] for k in skeys]
                ctrl = getattr(window, 'chk_shared_pressure_scale', None)
                shared = (ctrl is None or ctrl.isChecked()) if is_p else False
                count = 2 if has_B else 1
                indices = list(range(count)) if phase is None else [min(phase, count - 1)]
                needed = (0, 1) if (is_p and has_B and (shared or len(indices) == 2)) else tuple(indices)
                loaded = {i: _field_3d(window, f, skeys[i]) for i in needed}
                scale = specs[0].display_scale if is_p else 1.0
                lim_map = {i: (lo * scale, hi * scale) for i, (lo, hi) in zip(needed, field_color_limits([loaded[i] for i in needed], shared))}
                clim = [lim_map.get(i) for i in range(count)]
                sl = [loaded[i][:, :, k_mid] * (specs[i].display_scale if is_p else 1.0) if i in loaded else None for i in range(2)]
                if is_p: _plot_3d_pressure(canvas, sl[0], sl[1], xc, yc, res.dP_A_Pa, res.dP_B_Pa, z_info, phase=phase, color_limits=clim, shared=shared)
                else: _plot_3d_velocity_slice(canvas, sl[0], sl[1], xc, yc, z_info, phase=phase, color_limits=clim)
                h_fields, h_names, f_unit, f_fmt = [sl[i] for i in indices], [specs[i].symbol for i in indices], specs[0].display_unit, ('.5f' if is_p else '.2f')
            _set_hover(canvas, h_fields, h_names, f_unit, f_fmt, float(np.sum(dx)), float(np.sum(dy)), Nx, Ny, dx, dy, slice_index=k_mid)
            window.cache.mark_drawn(key)
        except Exception as e:
            traceback.print_exc(); _log.warning(f"[3D->2D canvas_{key}] {e}")
    _apply_watermark(window, res, (field,) if field is not None else ('temp', 'pres', 'vel'), y=0.005, adjust_layout=False)

def _begin_canvas_plot(canvas, nrows=1, ncols=1):
    canvas.fig.clear(); canvas.fig.patch.set_facecolor(_get_theme()['fig_bg'])
    axes = canvas.fig.subplots(nrows, ncols)
    canvas.axes = [axes if hasattr(axes, '__iter__') else [axes]]
    return axes

def _style_axis(ax, xlabel='x [mm]', ylabel='y [mm]', title='', title_size=13, label_size=11, tick_size=11):
    t = _get_theme(); ax.set_facecolor(t['ax_bg'])
    if title: ax.set_title(title, fontsize=title_size, fontweight='bold', color=t['ax_text'])
    ax.set_xlabel(xlabel, fontsize=label_size, color=t['ax_text']); ax.set_ylabel(ylabel, fontsize=label_size, color=t['ax_text'])
    ax.tick_params(labelsize=tick_size, colors=t['ax_text'])
    for sp in ax.spines.values(): sp.set_edgecolor(t['ax_spine'])

def _draw_3d_panels(canvas, fields, specs, limits, indices, xc, yc, left_titles, right_titles,
                    *, vertical, cb_shrink, cb_aspect, cb_ticks, title_sizes, adjust_kw):
    t = _get_theme()
    axes = np.atleast_1d(_begin_canvas_plot(canvas, *((len(indices), 1) if vertical else (1, len(indices)))))
    Y, X = np.meshgrid(yc, xc)
    for ax, idx in zip(axes, indices):
        lo, hi = limits[idx]
        cf = ax.contourf(X, Y, fields[idx], levels=np.linspace(lo, hi, 257), cmap=resolve_cmap(specs[idx].key), vmin=lo, vmax=hi)
        cb_kw = dict(ax=ax, shrink=cb_shrink, aspect=cb_aspect)
        if cb_ticks: cb_kw.update(ticks=np.linspace(lo, hi, 5), format=ScalarFormatter(useOffset=False))
        style_colorbar(canvas.fig.colorbar(cf, **cb_kw), t)
        _style_axis(ax, title='', title_size=title_sizes[0])
        ax.set_title(left_titles[idx], loc='left', fontsize=title_sizes[1], fontweight='bold', color=t['ax_text'])
        ax.set_title(right_titles[idx], loc='right', fontsize=title_sizes[2], color=t['mpl_subtitle'])
        try: ax.set_aspect('equal')
        except Exception: pass
    if not canvas.fig.get_constrained_layout(): canvas.fig.subplots_adjust(**adjust_kw)
    canvas.draw()

def _plot_3d_temperature(canvas, Ta_slice, Tb_slice, Ts_slice, xc, yc, z_info,
                         phase=None, unit='K', sync=True, color_limits=None):
    raw = [Ta_slice, Tb_slice, Ts_slice]
    slices = [kelvin_to_display(a, 'C') if a is not None else None for a in raw] if unit == '°C' else raw
    limits = color_limits if color_limits is not None else (
        field_color_limits(slices, shared=True) if sync else field_color_limits(slices[:2], shared=True) + field_color_limits(slices[2:])
    )
    specs = [RESULT_FIELD_SPECS[k] for k in ('Ta', 'Tb', 'Ts')]
    _draw_3d_panels(canvas, slices, specs, limits, list(range(3)) if phase is None else [phase], xc, yc,
                    [f'{s.symbol_tex} [{unit}]' for s in specs], ('流体 A', '流体 B', '固体'),
                    vertical=True, cb_shrink=0.85, cb_aspect=18, cb_ticks=True, title_sizes=(13, 12, 9.5),
                    adjust_kw=dict(left=0.11, right=0.97, top=0.86, bottom=0.14, hspace=0.45))

def _plot_3d_ab_slices(canvas, slice_a, slice_b, xc, yc, spec_keys, left_fmt, right_label,
                       *, phase=None, color_limits=None, shared=False):
    has_b = slice_b is not None or (color_limits is not None and len(color_limits) > 1)
    specs = [RESULT_FIELD_SPECS[spec_keys[0]]] + ([RESULT_FIELD_SPECS[spec_keys[1]]] if has_b else [])
    fields = [slice_a] + ([slice_b] if has_b else [])
    limits = color_limits if color_limits is not None else field_color_limits(fields, shared)
    _draw_3d_panels(canvas, fields, specs, limits, range(len(fields)) if phase is None else [min(phase, len(fields) - 1)],
                    xc, yc, [left_fmt.format(spec=s) for s in specs], [f'流体 {s.phase} · {right_label}' for s in specs],
                    vertical=False, cb_shrink=0.9, cb_aspect=25, cb_ticks=False, title_sizes=(11, 11, 9),
                    adjust_kw=dict(left=.11, right=.96, top=.86, bottom=.14, wspace=.25))

def _plot_3d_pressure(canvas, P_slice_A_kPa, P_slice_B_kPa, xc, yc, dP_A, dP_B, z_info, phase=None, color_limits=None, shared=True):
    _plot_3d_ab_slices(canvas, P_slice_A_kPa, P_slice_B_kPa, xc, yc, ('P_fA', 'P_fB'),
                       '{spec.symbol_tex} abs [{spec.display_unit}]', 'A/B 共用色标' if shared else '独立色标',
                       phase=phase, color_limits=color_limits, shared=shared)

def _plot_3d_velocity_slice(canvas, vmag_slice_A, vmag_slice_B, xc, yc, z_info, phase=None, color_limits=None):
    _plot_3d_ab_slices(canvas, vmag_slice_A, vmag_slice_B, xc, yc, ('vmag_A', 'vmag_B'),
                       '{spec.symbol_tex} [{spec.display_unit}]', '独立色标',
                       phase=phase, color_limits=color_limits, shared=False)
