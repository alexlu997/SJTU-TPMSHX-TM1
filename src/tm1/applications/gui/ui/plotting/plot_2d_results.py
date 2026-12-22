import logging
import numpy as np
from matplotlib.ticker import ScalarFormatter
from tm1.data_types.validator import kelvin_to_display
from tm1.postprocess.result_display import RESULT_FIELD_SPECS, extrapolation_watermark
from tm1.applications.gui.ui.theme.theme import get_theme, resolve_cmap
from tm1.applications.gui.ui.vis3d.constants import field_color_limits

def _phase_indices(window, count):
    phase = getattr(window, '_field_phase', None)
    return list(range(count)) if phase is None else [min(phase, count - 1)]

def _field_2d(window, r, key):
    return r[key] if r.get(key) is not None else window.cache.read_field(key, '2d')

def _temp_color_limits(loaded_t, needed, sync, unit_key):
    if sync:
        lim_map = dict(zip(needed, field_color_limits([loaded_t[i] for i in needed], shared=True)))
    elif needed == (2,):
        lim_map = {2: field_color_limits([loaded_t[2]])[0]}
    else:
        fl = field_color_limits([loaded_t[0], loaded_t[1]], shared=True)
        lim_map = {0: fl[0], 1: fl[1], **({2: field_color_limits([loaded_t[2]])[0]} if 2 in loaded_t else {})}
    return {i: (kelvin_to_display(lo, unit_key), kelvin_to_display(hi, unit_key)) for i, (lo, hi) in lim_map.items()}

def _apply_watermark(window, res, fields, *, y=0.008, adjust_layout=True):
    if not (wm := extrapolation_watermark(res.metadata, res.extrap_reasons)):
        return
    tw = get_theme().get('warn', '#B45309')
    for f in fields:
        if (cv := getattr(window, f'canvas_{f}', None)) is None:
            continue
        try:
            if adjust_layout:
                if (eng := cv.fig.get_layout_engine()) is not None and hasattr(eng, "set"): eng.set(rect=(0.0, 0.05, 1.0, 0.95))
                elif not cv.fig.get_constrained_layout(): cv.fig.subplots_adjust(bottom=0.18)
            cv.fig.text(0.5, y, wm, color=tw, fontsize=8, ha='center', va='bottom', fontweight='bold', alpha=0.85)
            cv.draw_idle()
        except Exception:
            pass

def _style_workbench_axes(ax, cb, theme, title, subtitle, *, show_xlabel=True):
    from tm1.applications.gui.ui.plotting.matplotlib_canvas import style_field_axes
    style_field_axes(ax, cb, theme, title, subtitle, show_xlabel=show_xlabel)
    ax.tick_params(labelsize=11); ax.xaxis.label.set_fontsize(11); ax.yaxis.label.set_fontsize(11)

def _set_hover(canvas, fields, names, unit, fmt, L, H, N_x, N_y, dx, dy, **extra):
    canvas._hover_data = {'fields': fields, 'names': names, 'unit': unit, 'fmt': fmt,
                          'L': L, 'H': H, 'Nx': N_x, 'Ny': N_y, 'dx_arr': dx, 'dy_arr': dy, **extra}

def _prep_canvas(canvas, theme, nrows=1):
    canvas.fig.clear(); canvas.fig.patch.set_facecolor(theme['fig_bg'])
    axes = np.atleast_1d(canvas.fig.subplots(nrows, 1))
    canvas.axes = [list(axes)]
    return axes

def _draw_contour_panel(canvas, ax, x, y, L_mm, H_mm, data, spec, lo, hi, theme,
                        title, subtitle, *, show_xlabel=True, with_colorbar=True, cb_ticks=None):
    from tm1.applications.gui.ui.plotting.matplotlib_canvas import pad_field_to_edges
    ax.set_facecolor(theme['ax_bg'])
    Xp, Yp, Fp = pad_field_to_edges(x, y, data, L_mm, H_mm)
    cf = ax.contourf(Xp, Yp, Fp, levels=np.linspace(lo, hi, 129), cmap=resolve_cmap(spec.key), vmin=lo, vmax=hi)
    ax.set_xlim(0, L_mm); ax.set_ylim(0, H_mm)
    cb = None
    if with_colorbar:
        cb_kw = dict(ax=ax, shrink=0.9, aspect=25, format=ScalarFormatter(useOffset=False))
        if cb_ticks is not None: cb_kw['ticks'] = cb_ticks
        cb = canvas.fig.colorbar(cf, **cb_kw)
    _style_workbench_axes(ax, cb, theme, title, subtitle, show_xlabel=show_xlabel)
    return cf

def ensure_result_plot(window, field):
    if window.cache.is_drawn(field): return True
    result_3d = window.cache.get_result('3d')
    if result_3d is None and window.cache.get_result('2d') is None: return False
    detail = '请查看计算日志。'
    try:
        if result_3d is not None:
            from tm1.applications.gui.ui.plotting.plot_3d_results import _render_2d_slices_from_3d
            _render_2d_slices_from_3d(window, result_3d, field=field)
        else:
            finalize_plots(window, field=field)
    except Exception as exc:
        logging.getLogger(__name__).exception("Could not render %s", field)
        detail = str(exc)
    else:
        if window.cache.is_drawn(field): return True
    window.cache.replace_drawn_tabs(set(window.cache.get_drawn_tabs()) - {field})
    if (canvas := getattr(window, f'canvas_{field}', None)) is not None:
        canvas.fig.clear(); canvas._hover_data = None; canvas.draw_idle()
    if hasattr(window, 'dialogs'):
        window.dialogs.notify(f"场图显示失败：{detail}", kind="error", duration_ms=8000)
    return False

def redraw_result_fields(window):
    fields = {'temp', 'pres', 'vel'}
    window.cache.replace_drawn_tabs(set(window.cache.get_drawn_tabs()) - fields)
    visible = set(window.workbench.split_tabs or (window.workbench.active_tab,)) | {
        k for k, d in window.workbench.detached_canvases.items() if d.isVisible()
    }
    for field in visible & fields: ensure_result_plot(window, field)

def _draw_zone_overlays(ax, zones, theme):
    if not zones: return
    style = dict(color=theme['zone_line'], ls='--', lw=0.8, alpha=0.6)
    if (bounds := zones.get('boundaries')) is not None:
        fn = ax.axhline if (zones.get('axis_dir') or 'y') == 'y' else ax.axvline
        for b in bounds: fn(b * 1000, **style)
    for b in zones.get('boundaries_x') or (): ax.axvline(x=b * 1000, **style)
    for b in zones.get('boundaries_y') or (): ax.axhline(y=b * 1000, **style)

def plot_temperature_3panel(window, r, _t, zones=None):
    u, N_x, N_y, L, H = window._temp_unit, r['N_x'], r['N_y'], r['L'], r['H']
    unit = '°C' if u == 'C' else 'K'
    canvas, selected = window.canvas_temp, _phase_indices(window, 3)
    axes = _prep_canvas(canvas, _t, len(selected))
    dx, dy = r.get('dx_arr', np.full(N_x, L / N_x)), r.get('dy_arr', np.full(N_y, H / N_y))
    x, y = (np.cumsum(dx) - dx / 2) * 1000, (np.cumsum(dy) - dy / 2) * 1000
    try: sync = bool(window.chk_sync_colorbar_T.isChecked())
    except Exception: sync = True
    t_keys = ('Ta', 'Tb', 'Ts')
    needed = (0, 1, 2) if (sync or len(selected) > 1) else ((2,) if selected == [2] else (0, 1))
    raw = {i: _field_2d(window, r, t_keys[i]) for i in needed}
    limits = _temp_color_limits(raw, needed, sync, u)
    disp = {i: kelvin_to_display(raw[i], u) for i in selected}
    specs, subs, shared_bar = [RESULT_FIELD_SPECS[k] for k in t_keys], ("流体 A", "流体 B", "固体"), bool(sync and len(selected) > 1)
    last_cf, (last_lo, last_hi) = None, limits[selected[0]]
    for pos_i, (ax, idx) in enumerate(zip(axes, selected)):
        lo, hi = limits[idx]
        last_cf, last_lo, last_hi = _draw_contour_panel(
            canvas, ax, x, y, L * 1000.0, H * 1000.0, disp[idx], specs[idx], lo, hi, _t,
            f"{specs[idx].symbol_tex}  [{unit}]", subs[idx], show_xlabel=(pos_i == len(selected) - 1),
            with_colorbar=not shared_bar, cb_ticks=np.linspace(lo, hi, 5),
        ), lo, hi
        _draw_zone_overlays(ax, zones, _t)
    if shared_bar and last_cf is not None:
        from tm1.applications.gui.ui.plotting.matplotlib_canvas import style_colorbar
        style_colorbar(canvas.fig.colorbar(last_cf, ax=list(axes), shrink=0.92, aspect=30,
                                           ticks=np.linspace(last_lo, last_hi, 5), format=ScalarFormatter(useOffset=False)), _t)
    if not canvas.fig.get_constrained_layout():
        canvas.fig.subplots_adjust(left=0.11, right=0.96, top=0.89, bottom=0.14, hspace=0.34)
    canvas.draw()
    _set_hover(canvas, [disp[i] for i in selected], [specs[i].symbol for i in selected], unit, '.2f', L, H, N_x, N_y, dx, dy)

def finalize_plots(window, field="temp"):
    _t, result = get_theme(), window.cache.get_result('2d')
    r, zones = result.fields, result.zones
    N_x, N_y, L, H = r['N_x'], r['N_y'], r['L'], r['H']
    if field == "temp": plot_temperature_3panel(window, r, _t, zones=zones)
    dx, dy = r.get('dx_arr', np.full(N_x, L / N_x)), r.get('dy_arr', np.full(N_y, H / N_y))
    x, y = (np.cumsum(dx) - dx / 2) * 1000, (np.cumsum(dy) - dy / 2) * 1000
    selected = _phase_indices(window, 2)
    if field == "pres":
        p_specs, p_keys = (RESULT_FIELD_SPECS['P_fA'], RESULT_FIELD_SPECS['P_fB']), ('P_fA', 'P_fB')
        ctrl = getattr(window, 'chk_shared_pressure_scale', None)
        shared = ctrl is None or ctrl.isChecked()
        needed = (0, 1) if (len(selected) == 2 or shared) else (selected[0],)
        p_disp = {i: _field_2d(window, r, p_keys[i]) * p_specs[i].display_scale for i in needed}
        canvas = window.canvas_pres
        if len(selected) == 2:
            canvas.plot_pressure(p_disp[0], p_disp[1], N_x, N_y, L, H,
                                 f"A:{window._DIR_MAP[r['dir_A']]} B:{window._DIR_MAP[r['dir_B']]}",
                                 dx_arr=r.get('dx_arr'), dy_arr=r.get('dy_arr'), shared=shared)
        else:
            ax, idx = _prep_canvas(canvas, _t, 1)[0], selected[0]
            spec = p_specs[idx]
            lo, hi = field_color_limits([p_disp[i] for i in needed], shared)[needed.index(idx)]
            _draw_contour_panel(canvas, ax, x, y, L * 1000, H * 1000, p_disp[idx], spec, lo, hi, _t,
                                f'{spec.symbol_tex} abs [{spec.display_unit}]',
                                'A/B 共用色标' if shared else f'流体 {spec.phase} 独立色标')
            if not canvas.fig.get_constrained_layout(): canvas.fig.subplots_adjust(left=.11, right=.96, top=.89, bottom=.14)
            canvas.draw()
        _set_hover(canvas, [p_disp[i] for i in selected], [p_specs[i].symbol for i in selected],
                   p_specs[0].display_unit, '.5f', L, H, N_x, N_y, dx, dy)
    elif field == "vel":
        canvas, v_keys = window.canvas_vel, ('vmag_A', 'vmag_B')
        axes_v = _prep_canvas(canvas, _t, len(selected))
        v_specs, v_subs = (RESULT_FIELD_SPECS['vmag_A'], RESULT_FIELD_SPECS['vmag_B']), ("流体 A", "流体 B")
        v_arr = {i: _field_2d(window, r, v_keys[i]) for i in selected}
        v_lim = dict(zip(selected, field_color_limits([v_arr[i] for i in selected])))
        for pos_i, (ax, idx) in enumerate(zip(axes_v, selected)):
            spec, (lo, hi) = v_specs[idx], v_lim[idx]
            _draw_contour_panel(canvas, ax, x, y, L * 1000.0, H * 1000.0, v_arr[idx], spec, lo, hi, _t,
                                f"{spec.symbol_tex}  [{spec.display_unit}]", f"{v_subs[idx]} 独立色标",
                                show_xlabel=(pos_i == len(selected) - 1))
            ax.grid(True, alpha=0.15, linewidth=0.5, color=_t['ax_text'])
            _draw_zone_overlays(ax, zones, _t)
        if not canvas.fig.get_constrained_layout():
            canvas.fig.subplots_adjust(left=0.11, right=0.96, top=0.89, bottom=0.14, hspace=0.32)
        canvas.draw()
        _set_hover(canvas, [v_arr[i] for i in selected], [v_specs[i].symbol for i in selected],
                   v_specs[0].display_unit, '.2f', L, H, N_x, N_y, dx, dy)
    window._update_tout(-1)
    _apply_watermark(window, result, (field,))
    window.cache.mark_drawn(field)
