from __future__ import annotations
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout
from tm1.applications.design.sensitivity import METRICS, SCOPE_NOTE, SWEEP_PARAMS
from tm1.applications.gui.ui.plotting.matplotlib_canvas import MatplotlibCanvas
from tm1.applications.gui.ui.theme.theme import get_theme, resolve_cmap

_PARAM_ATTRS = {'L_cell': 'le_Lcell', 't': 'le_t', 'u_A': 'le_uA'}
_RPC_NAMES = {'L_cell': 'L_cell_mm', 't': 't_wall_mm', 'u_A': 'u_A_mps', 'T_in': 'T_in_K', 'P_in': 'P_in_Pa'}

class SensitivityDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self._window, self._revision, self._grid_params = window, 0, None
        self.finished.connect(self._discard_request)
        self.setWindowTitle("Sensitivity sweep"); self.resize(980, 720)
        t = get_theme()
        surface, border, sub = t.get('surface_raised', t['card_bg']), t.get('border_subtle', t['card_border']), t.get('sub_fg', t['fg'])
        self.setStyleSheet(f"QDialog{{background:{surface}; color:{t['fg']};}}")
        root = QVBoxLayout(self); root.setContentsMargins(16, 14, 16, 14); root.setSpacing(12)

        from tm1.applications.gui.ui.widgets.field_factory import default_factory
        tm = default_factory().theme
        ctrl = QHBoxLayout(); ctrl.setSpacing(10)
        self._combo_x, self._combo_y, self._combo_m = QComboBox(), QComboBox(), QComboBox()
        for key, lbl, unit, *_ in SWEEP_PARAMS:
            self._combo_x.addItem(f"{lbl} [{unit}]", key); self._combo_y.addItem(f"{lbl} [{unit}]", key)
        for key, lbl, unit in METRICS: self._combo_m.addItem(f"{lbl} [{unit}]", key)
        for cb, idx in ((self._combo_x, 0), (self._combo_y, 1), (self._combo_m, 3)):
            cb.setCurrentIndex(idx); cb.setStyleSheet(tm.style('COMBO')); cb.setFixedHeight(30)
            cb.currentIndexChanged.connect(self._invalidate_grid)
        self._le_steps = QLineEdit("9"); self._le_steps.textChanged.connect(self._invalidate_grid)
        self._le_steps.setFixedWidth(56); self._le_steps.setStyleSheet(tm.style('INP'))
        self._le_steps.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for text, w, stretch in (("X axis:", self._combo_x, 1), ("Y axis:", self._combo_y, 1),
                                 ("Metric:", self._combo_m, 1), ("Steps:", self._le_steps, 0)):
            lbl = QLabel(text); lbl.setStyleSheet(tm.style('LBL')); ctrl.addWidget(lbl); ctrl.addWidget(w, stretch)
        btn = self._btn_run = QPushButton("Run sweep")
        btn.setFixedHeight(32); btn.setMinimumWidth(120); btn.setStyleSheet(tm.style('BTN_PRIMARY'))
        btn.clicked.connect(self._run_sweep); ctrl.addWidget(btn); root.addLayout(ctrl)

        self._canvas = MatplotlibCanvas(1, 1, figsize=(9, 6))
        self._canvas.setStyleSheet(f"background:{t['card_bg']}; border:1px solid {border};border-radius:6px;")
        root.addWidget(self._canvas, 1)
        self._hint = QLabel(SCOPE_NOTE); self._hint.setWordWrap(True)
        self._hint.setStyleSheet(f"color:{sub}; font-size:9pt; font-style:italic;background:transparent; border:none;")
        root.addWidget(self._hint)
        self._canvas.mpl_connect('button_press_event', self._on_click)

    def _discard_request(self, *_):
        self._revision += 1; self._btn_run.setEnabled(True)

    def _invalidate_grid(self, *_, message="Selection changed — click ‘Run sweep’."):
        self._discard_request(); self._hint.setText(SCOPE_NOTE); self._grid_params = None
        try:
            fig = self._canvas.fig; fig.clear(); ax, t = fig.add_subplot(111), get_theme()
            ax.set_facecolor(t.get('ax_bg', '#fff'))
            ax.text(0.5, 0.5, message, ha='center', va='center', color=t.get('sub_fg', '#888'), fontsize=10, transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([]); self._canvas.draw_idle()
        except Exception: pass

    def _collect_fixed_params(self, swept_keys):
        from tm1.model_configs.model_parameters import air_max_pressure_pa, air_pressure_limit_error_zh
        from tm1.applications.gui.ui.shell.window_config import CONFIG_FIELDS, _selected_topology
        w = self._window; p_def = next(f.default for f in CONFIG_FIELDS if f.widget == 'le_PinA')
        def read(attr, label, *, default=None):
            widget = getattr(w, attr)
            try: val = w._temp_to_K(widget) if attr == 'le_TinA' else (float(txt) if (txt := widget.text().strip()) or default is None else default)
            except (ValueError, OverflowError): raise ValueError(f"{label} must be a finite number greater than zero.") from None
            if not np.isfinite(val) or val <= 0: raise ValueError(f"{label} must be a finite number greater than zero.")
            return val
        fixed = {'tpms': _selected_topology(w.combo_tpms), 'T_in': read('le_TinA', 'Fluid A inlet temperature (absolute K)'),
                 'P_in': read('le_PinA', 'Fluid A inlet pressure (Pa)', default=p_def)}
        if fixed['P_in'] >= air_max_pressure_pa(): raise ValueError(air_pressure_limit_error_zh('A'))
        for key, label, unit, *_ in SWEEP_PARAMS:
            if key not in swept_keys: fixed[key] = read(_PARAM_ATTRS[key], f"{label} ({unit})")
        return fixed

    def _run_sweep(self):
        from shiboken6 import isValid
        from tm1.applications.gui.ui.shell.window_config import _parse_fluid_label
        kx, ky, km = self._combo_x.currentData(), self._combo_y.currentData(), self._combo_m.currentData()
        try:
            if (fluid := _parse_fluid_label(getattr(self._window, 'combo_fluidA', None))) != 'air':
                self._invalidate_grid(message="Fluid A must be Air.")
                self._hint.setText(f"Cannot run: Fluid A must be Air (selected: {fluid}). " + SCOPE_NOTE); return
            self._hint.setText(SCOPE_NOTE)
            if kx == ky: self._window.dialogs.notify("扫描轴不能相同。", kind="warn", duration_ms=5000); return
            fixed = self._collect_fixed_params((kx, ky))
        except ValueError as exc:
            self._invalidate_grid(message=str(exc)); self._hint.setText(f"Cannot run: {exc} " + SCOPE_NOTE); return
        try: n = max(3, min(25, int(self._le_steps.text())))
        except Exception: n = 9
        params = {'topology': fixed['tpms'], 'fixed': {_RPC_NAMES[k]: v for k, v in fixed.items() if k != 'tpms'},
                  'x_axis': _RPC_NAMES[kx], 'y_axis': _RPC_NAMES[ky], 'metric': km, 'steps': n}
        self._revision += 1; rev, form = self._revision, self._window._form_revision
        self._btn_run.setEnabled(False); self._hint.setText("正在扫描…")

        def current():
            if not isValid(self) or self._window._close_pending or rev != self._revision: return False
            self._btn_run.setEnabled(True)
            if form != self._window._form_revision:
                self._invalidate_grid(message="输入已更改，请重新扫描。"); return False
            return True

        def received(res):
            if not current(): return
            self._grid_params = dict(xs=np.asarray(res['xs']), ys=np.asarray(res['ys']), grid=np.asarray(res['grid'], dtype=float),
                                     key_x=kx, key_y=ky, key_m=km, fixed=fixed)
            self._plot(); self._hint.setText(res['scope_note'])
            if count := res['failure_count']:
                self._window.dialogs.notify(f"参数扫描有 {count}/{n * n} 个点失败（以空白显示）：{res['first_failure']}", kind="warn", duration_ms=8000)

        def failed(error):
            if current(): self._invalidate_grid(message=error['message']); self._hint.setText(error['message'])

        self._window.worker_link.call('design.sensitivity_sweep', params, received, failed)

    def _plot(self):
        if (gp := self._grid_params) is None: return
        xs, ys, grid = gp['xs'], gp['ys'], gp['grid']
        t, fig = get_theme(), self._canvas.fig
        fig.clear(); fig.patch.set_facecolor(t['fig_bg'])
        ax = self._grid_axes = fig.add_subplot(111); ax.set_facecolor(t['ax_bg'])
        im = ax.pcolormesh(xs, ys, grid, shading='nearest', cmap=resolve_cmap('design'))
        try: ax.contour(xs, ys, grid, levels=np.linspace(np.nanmin(grid), np.nanmax(grid), 8), colors='white', alpha=0.35, linewidths=0.6)
        except Exception: pass
        lmap, mmap = {k: (l, u) for k, l, u, *_ in SWEEP_PARAMS}, {k: (l, u) for k, l, u in METRICS}
        xl, xu = lmap.get(gp['key_x'], (gp['key_x'], '')); yl, yu = lmap.get(gp['key_y'], (gp['key_y'], ''))
        ml, mu = mmap.get(gp['key_m'], (gp['key_m'], ''))
        ax.set_xlabel(f"{xl}  [{xu}]", fontsize=10, color=t['ax_text'])
        ax.set_ylabel(f"{yl}  [{yu}]", fontsize=10, color=t['ax_text'])
        ax.set_title(f"Air sensitivity — {ml}\nPressure loss: CFD baseline", fontsize=12, color=t['ax_text'], loc='left', pad=6)
        ax.tick_params(colors=t['ax_text'], labelsize=9)
        for sp in ax.spines.values(): sp.set_edgecolor(t['ax_spine'])
        cb = fig.colorbar(im, ax=ax); cb.set_label(f"{ml}  [{mu}]", fontsize=9, color=t['ax_text'])
        cb.ax.tick_params(colors=t['ax_text'], labelsize=8); cb.outline.set_edgecolor(t['ax_spine'])
        fig.subplots_adjust(left=0.10, right=0.92, top=0.92, bottom=0.10); self._canvas.draw()

    def _on_click(self, event):
        if (gp := self._grid_params) is None or event.inaxes is not getattr(self, '_grid_axes', None) or event.xdata is None or event.ydata is None:
            return
        xs, ys = gp['xs'], gp['ys']
        i, j = int(np.argmin(np.abs(xs - event.xdata))), int(np.argmin(np.abs(ys - event.ydata)))
        if not np.isfinite(gp['grid'][j, i]): return
        from tm1.applications.gui.ui.shell.window_config import _parse_fluid_label
        try:
            if _parse_fluid_label(self._window.combo_fluidA) != 'air': raise ValueError("Fluid A must be Air.")
            if self._collect_fixed_params((gp['key_x'], gp['key_y'])) != gp['fixed']: raise ValueError("Fixed inputs changed — click ‘Run sweep’.")
        except ValueError as exc:
            self._invalidate_grid(message=str(exc)); self._hint.setText(f"Cannot load: {exc} " + SCOPE_NOTE); return
        vx, vy = float(xs[i]), float(ys[j])
        self._window.case_files.invalidate_results_for_preset_load()
        for key, val in ((gp['key_x'], vx), (gp['key_y'], vy)):
            if (attr := _PARAM_ATTRS.get(key)) and (le := getattr(self._window, attr, None)) is not None:
                le.setText(f"{val:.4g}")
                try: le.editingFinished.emit()
                except Exception: pass
        self._window.dialogs.notify(f"已载入 {gp['key_x']}={vx:.3g}, {gp['key_y']}={vy:.3g}，关闭弹窗后即可计算。", kind="info", duration_ms=6000)

def open_sensitivity(window): SensitivityDialog(window).exec()
