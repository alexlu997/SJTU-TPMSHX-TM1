from __future__ import annotations
import numpy as np
from PySide6.QtWidgets import QMessageBox
from tm1.data_types.validator import kelvin_to_display
from tm1.applications.gui.ui.theme.symbols import MPL
from tm1.applications.gui.ui.theme.theme import get_theme, resolve_cmap
from tm1.applications.gui.ui.vis3d.constants import field_color_limits

def _remove_thumb_axes(fig, canvas) -> None:
    for ax in getattr(canvas, "_thumb_axes", ()):
        if ax in fig.axes: fig.delaxes(ax)
    canvas._thumb_axes = ()

def _read_2d_field(window, fields, key):
    return fields[key] if fields.get(key) is not None else window.cache.read_field(key, "2d")

def _render_2d_thumbnail_axes(window, fig) -> bool:
    if (result := window.cache.get_result("2d")) is None: return False
    fields = result.fields or {}
    Ta, dx, dy = _read_2d_field(window, fields, "Ta"), fields.get("dx_arr"), fields.get("dy_arr")
    if Ta is None or dx is None or dy is None: return False
    dx_a, dy_a = np.asarray(dx, dtype=float), np.asarray(dy, dtype=float)
    if (dx_a.ndim != 1 or dy_a.ndim != 1 or (len(dx_a), len(dy_a)) != Ta.shape
            or not (np.all(np.isfinite(dx_a)) and np.all(dx_a > 0.0) and np.all(np.isfinite(dy_a)) and np.all(dy_a > 0.0))):
        return False
    x_edges, y_edges = np.concatenate(([0.0], np.cumsum(dx_a) * 1000.0)), np.concatenate(([0.0], np.cumsum(dy_a) * 1000.0))
    u = window._temp_unit
    sync = bool(getattr(window, "chk_sync_colorbar_T", None) and window.chk_sync_colorbar_T.isChecked())
    temps = [Ta] + [arr for k in (("Tb", "Ts") if sync else ("Tb",)) if (arr := _read_2d_field(window, fields, k)) is not None]
    lo, hi = (kelvin_to_display(v, u) for v in field_color_limits(temps, shared=True)[0])
    theme = get_theme()
    inset, cax = fig.add_axes([0.11, 0.10, 0.76, 0.27]), fig.add_axes([0.89, 0.10, 0.020, 0.27])
    mesh = inset.pcolormesh(x_edges, y_edges, kelvin_to_display(Ta, u).T, cmap=resolve_cmap("temperature"), vmin=lo, vmax=hi, shading="flat")
    inset.set_xlim(x_edges[0], x_edges[-1]); inset.set_ylim(y_edges[0], y_edges[-1])
    inset.set_aspect("equal", adjustable="box"); inset.set_facecolor(theme["ax_bg"])
    inset.set_xlabel(MPL["x_mm"], color=theme["ax_text"], fontsize=9); inset.set_ylabel(MPL["y_mm"], color=theme["ax_text"], fontsize=9)
    inset.tick_params(colors=theme["ax_text"], labelsize=8.5)
    inset.set_title("上次结果 · 流体 A", loc="left", color=theme["sub"], fontsize=9.5, pad=4)
    inset.set_title(f"{MPL['T_fA']} [{'°C' if u == 'C' else 'K'}]", loc="right", color=theme["sub"], fontsize=9.5, pad=4)
    for sp in inset.spines.values(): sp.set_edgecolor(theme["border_strong"]); sp.set_linewidth(0.8)
    cb = fig.colorbar(mesh, cax=cax)
    cb.ax.tick_params(colors=theme["ax_text"], labelsize=8)
    cb.outline.set_edgecolor(theme["border_strong"]); cb.outline.set_linewidth(0.7)
    window.canvas_layout._thumb_axes = (inset, cax)
    return True

def _draw_last_2d_thumbnail(window, *, reset_when_missing: bool = False) -> None:
    canvas = window.canvas_layout; _remove_thumb_axes(canvas.fig, canvas)
    main_ax = canvas.axes[0][0] if getattr(canvas, "axes", None) else None
    if _render_2d_thumbnail_axes(window, canvas.fig):
        if main_ax is not None: main_ax.set_position([0.11, 0.49, 0.76, 0.41])
    elif reset_when_missing and main_ax is not None:
        main_ax.set_position([0.11, 0.14, 0.80, 0.76])

def refresh_last_2d_thumbnail(window) -> None:
    canvas = getattr(window, "canvas_layout", None)
    if canvas is None or getattr(canvas, "_layout_mode", None) != "2d": return
    _draw_last_2d_thumbnail(window, reset_when_missing=True); canvas.draw_idle()

def draw_layout(window, *, switch_tab: bool = True):
    try: L, H = float(window.le_L.text()), float(window.le_H.text())
    except ValueError: QMessageBox.warning(window, "输入错误", "请先填写计算域长度和横向尺寸。"); return
    canvas, theme = window.canvas_layout, get_theme()
    canvas._preview_axes, canvas._thumb_axes = None, ()
    canvas.fig.clear()
    if hasattr(window, "combo_dim") and window.combo_dim.currentIndex() == 1:
        try: Lz = float(window.le_Lz.text())
        except ValueError: QMessageBox.warning(window, "输入错误", "请先填写计算域厚度 Lz。"); return
        canvas._layout_mode = "3d"
        ax = canvas.fig.add_subplot(111, projection="3d")
        canvas.axes, canvas._preview_axes = [[ax]], ax
        canvas.setToolTip("左键拖动旋转；滚轮缩放")
        from tm1.applications.gui.ui.plotting.port_preview_3d import draw_layout_rect_3d
        draw_layout_rect_3d(window, ax, L, H, Lz); ax.set_facecolor(theme["fig_bg"])
    else:
        canvas._layout_mode = "2d"
        if hasattr(canvas, "_orig_wheel_event"): canvas.wheelEvent = canvas._orig_wheel_event
        ax = canvas.fig.add_subplot(111); canvas.axes = [[ax]]
        draw_layout_rect(window, ax, L * 1000, H * 1000)
        ax.set_xlabel(MPL["x_mm"], color=theme["ax_text"]); ax.set_ylabel(MPL["y_mm"], color=theme["ax_text"])
        ax.set_aspect("equal"); ax.set_facecolor(theme["ax_bg"]); ax.tick_params(colors=theme["ax_text"])
        for sp in ax.spines.values(): sp.set_edgecolor(theme["ax_spine"])
        _draw_last_2d_thumbnail(window)
    canvas.fig.set_facecolor(theme["fig_bg"])
    window.cache.mark_drawn("layout")
    if hasattr(window, "btn_export"): window.btn_export.setEnabled(True)
    if switch_tab: window.workbench.switch_tab("layout")
    from PySide6.QtCore import QTimer
    QTimer.singleShot(0, canvas, canvas.draw_idle)

def draw_layout_rect(window, ax, Lmm, Hmm):
    from matplotlib.patches import Rectangle
    theme = get_theme()
    ax.add_patch(Rectangle((0, 0), Lmm, Hmm, fill=False, ec=theme["ax_text"], lw=1.8))
    def _draw_pipe(cfg, label, color, is_inlet):
        ctr = (cfg["in_ctr"] if is_inlet else cfg["out_ctr"]) * 1000
        w = (cfg["in_w"] if is_inlet else cfg["out_w"]) * 1000
        lo = ctr - w / 2
        wall = window._inlet_wall(cfg["dir"]) if is_inlet else window._outlet_wall(cfg["dir"])
        xy, rw, rh, txy, ha, va = {
            "left": ((-1.5, lo), 1.2, w, (3.5, ctr), "left", "center"),
            "right": ((Lmm + 0.3, lo), 1.2, w, (Lmm - 3.5, ctr), "right", "center"),
            "bottom": ((lo, -1.5), w, 1.2, (ctr, -3.5), "center", "top"),
        }.get(wall, ((lo, Hmm + 0.3), w, 1.2, (ctr, Hmm + 3.5), "center", "bottom"))
        ax.add_patch(Rectangle(xy, rw, rh, fc=color, ec="none", alpha=0.85))
        ax.annotate(f"{label} {'入口' if is_inlet else '出口'}", xy=txy, fontsize=8, color=color, ha=ha, va=va, fontweight="bold")
    cx, cy, dx, dy = Lmm / 2, Hmm / 2, Lmm * 0.2, Hmm * 0.2
    arrows = {0: (cx - dx, cy, cx + dx, cy), 1: (cx + dx, cy, cx - dx, cy), 2: (cx, cy - dy, cx, cy + dy), 3: (cx, cy + dy, cx, cy - dy)}
    for side, color in (("A", theme["inlet_color"]), ("B", theme["outlet_color"])):
        try: cfg = window._fluid_config(side)
        except ValueError: continue
        _draw_pipe(cfg, side, color, True); _draw_pipe(cfg, side, color, False)
        x0, y0, x1, y1 = arrows[cfg["dir"]]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
    if window.chk_zones.isChecked():
        z_ax, zf, tbl = window._zone_axis(), theme["zone_fill"], window.zone_table
        ncols = tbl.columnCount() if z_ax == "grid" else 4
        for r in range(tbl.rowCount()):
            items = [tbl.item(r, c) for c in range(ncols)]
            if any(it is None or not it.text().strip() for it in items): continue
            alpha = 0.08 if r % 2 == 0 else 0.15
            if z_ax == "grid":
                y0, y1, x0, x1 = (float(items[0].text()) / 100 * Hmm, float(items[1].text()) / 100 * Hmm,
                                  float(items[2].text()) / 100 * Lmm, float(items[3].text()) / 100 * Lmm)
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=zf, ec=zf, alpha=alpha, lw=0.5))
                ax.text((x0 + x1) / 2, (y0 + y1) / 2, f"{items[4].text()}/{items[5].text()}", color=zf, fontsize=6, ha="center", va="center", alpha=0.85)
            else:
                f0, f1, L_z, t_z = float(items[0].text()) / 100, float(items[1].text()) / 100, items[2].text(), items[3].text()
                is_y = z_ax == "y"
                p0, p1 = f0 * (Hmm if is_y else Lmm), f1 * (Hmm if is_y else Lmm)
                ax.add_patch(Rectangle(*(((0, p0), Lmm, p1 - p0) if is_y else ((p0, 0), p1 - p0, Hmm)), fc=zf, ec="none", alpha=alpha))
                tx, ty, txt, va, ha = (Lmm * 0.95, (p0 + p1) / 2, f"L={L_z} t={t_z}", "center", "right") if is_y else ((p0 + p1) / 2, Hmm * 0.05, f"L={L_z}\nt={t_z}", "bottom", "center")
                ax.text(tx, ty, txt, color=zf, fontsize=6, va=va, ha=ha, alpha=0.9)
                if f0 > 0.001: (ax.axhline if is_y else ax.axvline)(p0, color=zf, ls="--", lw=0.8, alpha=0.6)
    if (zmgr := getattr(window, "_zone_handle_mgr", None)) is not None:
        try: zmgr.draw_handles(ax, Lmm, Hmm)
        except Exception: pass
    ax.set_xlim(-8, Lmm + 8); ax.set_ylim(-8, Hmm + 8)
    ax.set_title("计算域", color=theme["ax_text"], fontsize=11, fontweight="bold")
