import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import LinearLocator, ScalarFormatter
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from tm1.postprocess.result_display import RESULT_FIELD_SPECS
from tm1.applications.gui.ui.theme.theme import get_theme, resolve_cmap
from tm1.applications.gui.ui.vis3d.constants import field_color_limits

def cell_index_mm(position_mm, widths_m):
    index = np.searchsorted(np.cumsum(widths_m), position_mm / 1000., side='right')
    return int(np.clip(index, 0, len(widths_m) - 1))

def pad_field_to_edges(x_mm, y_mm, field, L_mm, H_mm):
    xp = np.concatenate(([0.0], np.asarray(x_mm, float), [float(L_mm)]))
    yp = np.concatenate(([0.0], np.asarray(y_mm, float), [float(H_mm)]))
    Fp = np.pad(np.asarray(field, float), ((1, 1), (1, 1)), mode='edge')
    Yp, Xp = np.meshgrid(yp, xp)
    return Xp, Yp, Fp

def style_colorbar(cb, theme):
    cb.ax.set_facecolor(theme['fig_bg'])
    cb.ax.tick_params(labelsize=11, colors=theme['ax_text'], length=3, width=.6)
    cb.locator = LinearLocator(5)
    cb.formatter = ScalarFormatter(useOffset=False)
    cb.update_ticks()
    cb.outline.set_edgecolor(theme['ax_spine'])
    cb.outline.set_linewidth(.6)

def style_field_axes(ax, cb, _t, main_title, subtitle, *, show_xlabel=True):
    if cb is not None:
        style_colorbar(cb, _t)
    ax.set_title(main_title, fontsize=13, fontweight="bold",
                 color=_t['ax_text'], loc='left', pad=6)
    ax.text(0.99, 1.02, subtitle, transform=ax.transAxes,
            fontsize=9, color=_t['mpl_subtitle'], ha='right', va='bottom')
    ax.set_xlabel("x [mm]" if show_xlabel else "", fontsize=10, color=_t['ax_text'])
    ax.set_ylabel("y [mm]", fontsize=10, color=_t['ax_text'])
    ax.tick_params(labelsize=9, colors=_t['ax_text'], length=4, width=0.8)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.12, linewidth=0.4, color=_t['ax_text'])
    for spine in ax.spines.values():
        spine.set_edgecolor(_t['ax_spine']); spine.set_linewidth(0.8)

class MatplotlibCanvas(FigureCanvas):
    def __init__(self, nrows=1, ncols=3, figsize=(15, 4.5)):
        self.fig = Figure(figsize=figsize)
        axes_raw = self.fig.subplots(nrows, ncols)
        _t = get_theme()
        self.fig.patch.set_facecolor(_t['fig_bg'])
        if nrows == 1 and ncols == 1:
            self.axes = [[axes_raw]]
        elif nrows == 1:
            self.axes = [list(axes_raw)]
        elif ncols == 1:
            self.axes = [[ax] for ax in axes_raw]
        else:
            self.axes = [list(r) for r in axes_raw]
        for row in self.axes:
            for ax in row:
                ax.set_facecolor(_t['ax_bg'])
        super().__init__(self.fig)

    def inaxes(self, xy):
        axes = getattr(self, '_preview_axes', None)
        if axes in self.figure.axes and self.figure.bbox.contains(*xy):
            return axes
        return super().inaxes(xy)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        pixels = np.array([event.size().width(), event.size().height()])
        inches = pixels * self.device_pixel_ratio / self.figure.dpi
        self.figure.set_size_inches(np.nextafter(inches, np.inf), forward=False)

    def plot_pressure(self, P_A_kPa, P_B_kPa, N_x, N_y, L, H, mode="",
                       dx_arr=None, dy_arr=None, shared=True):
        _t = get_theme()
        from matplotlib.gridspec import GridSpec

        self.fig.clear()
        self.fig.patch.set_facecolor(_t['fig_bg'])

        gs = GridSpec(2, 1, figure=self.fig, height_ratios=[1, 1],
                      hspace=0.32, left=0.08, right=0.93, top=0.94, bottom=0.08)

        _dx = dx_arr if dx_arr is not None else np.full(N_x, L / N_x)
        _dy = dy_arr if dy_arr is not None else np.full(N_y, H / N_y)
        x = (np.cumsum(_dx) - _dx / 2) * 1000
        y = (np.cumsum(_dy) - _dy / 2) * 1000

        axes_p = [self.fig.add_subplot(gs[0]), self.fig.add_subplot(gs[1])]
        self.axes = [axes_p]

        spec_a, spec_b = RESULT_FIELD_SPECS['P_fA'], RESULT_FIELD_SPECS['P_fB']
        p_data = [
            (P_A_kPa, spec_a, "流体 A"),
            (P_B_kPa, spec_b, "流体 B"),
        ]
        _Lmm, _Hmm = L * 1000.0, H * 1000.0
        limits = field_color_limits([P_A_kPa, P_B_kPa], shared)
        last_cf = None
        for idx_p, (ax, (field, spec, subtitle), (lo, hi)) in enumerate(zip(axes_p, p_data, limits)):
            ax.set_facecolor(_t['ax_bg'])
            _Xp, _Yp, _Fp = pad_field_to_edges(x, y, field, _Lmm, _Hmm)
            cf = ax.contourf(_Xp, _Yp, _Fp, levels=np.linspace(lo, hi, 129),
                             cmap=resolve_cmap(spec.key), vmin=lo, vmax=hi)
            last_cf = cf
            ax.set_xlim(0, _Lmm); ax.set_ylim(0, _Hmm)
            cb = None
            if not shared:
                cb = self.fig.colorbar(cf, ax=ax, shrink=0.9, aspect=25,
                                       format=ScalarFormatter(useOffset=False))
            style_field_axes(
                ax, cb, _t, f"{spec.symbol_tex}  [{spec.display_unit}]", subtitle,
                show_xlabel=(idx_p == len(axes_p) - 1),
            )
        if shared and last_cf is not None:
            cb = self.fig.colorbar(last_cf, ax=axes_p, shrink=0.9, aspect=28,
                                   format=ScalarFormatter(useOffset=False))
            style_colorbar(cb, _t)

        _ = mode

        self.draw()
