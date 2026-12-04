"""Show the sensitivity heatmap and load a selected point into the main inputs."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QLineEdit,
)

from tm1.applications.design.sensitivity import METRICS, SCOPE_NOTE, SWEEP_PARAMS

from .theme import get_theme, resolve_cmap
from .matplotlib_canvas import MatplotlibCanvas


class SensitivityDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self._revision = 0
        self.finished.connect(self._discard_request)
        self.setWindowTitle("Sensitivity sweep")
        self.resize(980, 720)

        t = get_theme()
        _surface = t.get('surface_raised', t['card_bg'])
        _border = t.get('border_subtle', t['card_border'])
        _sub = t.get('sub_fg', t['fg'])

        self.setStyleSheet(
            f"QDialog{{background:{_surface}; color:{t['fg']};}}")

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14); root.setSpacing(12)

        # Control strip
        ctrl = QHBoxLayout(); ctrl.setSpacing(10)
        self._combo_x = QComboBox(); self._combo_y = QComboBox()
        self._combo_m = QComboBox()
        for key, lbl, unit, *_ in SWEEP_PARAMS:
            self._combo_x.addItem(f"{lbl} [{unit}]", key)
            self._combo_y.addItem(f"{lbl} [{unit}]", key)
        self._combo_x.setCurrentIndex(0)
        self._combo_y.setCurrentIndex(1)
        for key, lbl, unit in METRICS:
            self._combo_m.addItem(f"{lbl} [{unit}]", key)
        self._combo_m.setCurrentIndex(3)  # default h_v/(dP/L) ratio

        from .field_factory import default_factory
        _tm = default_factory().theme
        for cb in (self._combo_x, self._combo_y, self._combo_m):
            cb.setStyleSheet(_tm.style('COMBO'))
            cb.setFixedHeight(30)
            # 2026-05-20 UI sweep (Tier 21): invalidate the cached sweep
            # grid whenever an axis/metric selection changes. Without
            # this, the heatmap kept showing the PREVIOUS sweep's data
            # while the combos advertised new axes — clicking a cell
            # then loaded parameters decoded against the stale axis
            # mapping (wrong L_cell / t pushed into the main inputs).
            cb.currentIndexChanged.connect(self._invalidate_grid)

        self._le_steps = QLineEdit("9")
        self._le_steps.textChanged.connect(self._invalidate_grid)
        self._le_steps.setFixedWidth(56)
        self._le_steps.setStyleSheet(_tm.style('INP'))
        self._le_steps.setAlignment(Qt.AlignmentFlag.AlignCenter)

        lbl_x = QLabel("X axis:"); lbl_y = QLabel("Y axis:")
        lbl_m = QLabel("Metric:"); lbl_n = QLabel("Steps:")
        for l in (lbl_x, lbl_y, lbl_m, lbl_n):
            l.setStyleSheet(_tm.style('LBL'))

        ctrl.addWidget(lbl_x); ctrl.addWidget(self._combo_x, 1)
        ctrl.addWidget(lbl_y); ctrl.addWidget(self._combo_y, 1)
        ctrl.addWidget(lbl_m); ctrl.addWidget(self._combo_m, 1)
        ctrl.addWidget(lbl_n); ctrl.addWidget(self._le_steps)

        btn_run = QPushButton("Run sweep")
        btn_run.setFixedHeight(32)
        btn_run.setMinimumWidth(120)
        btn_run.setStyleSheet(_tm.style('BTN_PRIMARY'))
        btn_run.clicked.connect(self._run_sweep)
        ctrl.addWidget(btn_run)
        self._btn_run = btn_run
        root.addLayout(ctrl)

        # Heatmap canvas
        self._canvas = MatplotlibCanvas(1, 1, figsize=(9, 6))
        self._canvas.setStyleSheet(
            f"background:{t['card_bg']}; border:1px solid {_border};"
            "border-radius:6px;")
        root.addWidget(self._canvas, 1)

        # Hint footer
        hint = self._hint = QLabel(SCOPE_NOTE)
        hint.setWordWrap(True)
        hint.setStyleSheet(
            f"color:{_sub}; font-size:9pt; font-style:italic;"
            "background:transparent; border:none;")
        root.addWidget(hint)

        self._grid_params = None  # (X, Y, key_x, key_y, key_m)
        self._canvas.mpl_connect('button_press_event', self._on_click)

    def _discard_request(self, *_):
        self._revision += 1
        self._btn_run.setEnabled(True)

    def _invalidate_grid(self, *_, message="Selection changed — click ‘Run sweep’."):
        """Drop the cached sweep grid + clear the heatmap. Called when an
        axis/metric combo changes so a stale grid cannot be clicked.
        Added 2026-05-20 UI sweep (Tier 21)."""
        self._discard_request()
        self._hint.setText(SCOPE_NOTE)
        self._grid_params = None
        try:
            fig = self._canvas.fig
            fig.clear()
            ax = fig.add_subplot(111)
            t = get_theme()
            ax.set_facecolor(t.get('ax_bg', '#fff'))
            ax.text(0.5, 0.5, message,
                    ha='center', va='center', color=t.get('sub_fg', '#888'),
                    fontsize=10, transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
            self._canvas.draw_idle()
        except Exception:
            pass

    def _collect_fixed_params(self, swept_keys):
        """Read only the effective fixed inputs to this single-side estimate."""
        from .window_config import CONFIG_FIELDS, _selected_topology
        w = self._window
        pressure_default = next(field.default for field in CONFIG_FIELDS
                                if field.widget == 'le_PinA')

        def read(attr, label, *, default=None):
            widget = getattr(w, attr)
            try:
                if attr == 'le_TinA':
                    value = w._temp_to_K(widget)
                else:
                    text = widget.text().strip()
                    value = float(text) if text or default is None else default
            except (ValueError, OverflowError):
                raise ValueError(f"{label} must be a finite number greater than zero.") from None
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be a finite number greater than zero.")
            return value

        fixed = {
            'tpms': _selected_topology(w.combo_tpms),
            'T_in': read('le_TinA', 'Fluid A inlet temperature (absolute K)'),
            'P_in': read('le_PinA', 'Fluid A inlet pressure (Pa)', default=pressure_default),
        }
        from tm1.model_configs.model_parameters import (
            air_max_pressure_pa, air_pressure_limit_error_zh,
        )
        if fixed['P_in'] >= air_max_pressure_pa():
            raise ValueError(air_pressure_limit_error_zh('A'))
        attrs = {'L_cell': 'le_Lcell', 't': 'le_t', 'u_A': 'le_uA'}
        for key, label, unit, *_ in SWEEP_PARAMS:
            if key not in swept_keys:
                fixed[key] = read(attrs[key], f"{label} ({unit})")
        return fixed

    def _run_sweep(self):
        from .window_config import _parse_fluid_label
        key_x = self._combo_x.currentData()
        key_y = self._combo_y.currentData()
        key_m = self._combo_m.currentData()
        try:
            fluid = _parse_fluid_label(getattr(self._window, 'combo_fluidA', None))
            if fluid != 'air':
                self._invalidate_grid(message="Fluid A must be Air.")
                self._hint.setText(
                    f"Cannot run: Fluid A must be Air (selected: {fluid}). " + SCOPE_NOTE)
                return
            self._hint.setText(SCOPE_NOTE)
            if key_x == key_y:
                self._window.dialogs.notify("扫描轴不能相同。", kind="warn", duration_ms=5000)
                return
            fixed = self._collect_fixed_params((key_x, key_y))
        except ValueError as exc:
            self._invalidate_grid(message=str(exc))
            self._hint.setText(f"Cannot run: {exc} " + SCOPE_NOTE)
            return
        try:
            n = max(3, min(25, int(self._le_steps.text())))
        except Exception:
            n = 9
        from shiboken6 import isValid
        names = {'L_cell': 'L_cell_mm', 't': 't_wall_mm', 'u_A': 'u_A_mps',
                 'T_in': 'T_in_K', 'P_in': 'P_in_Pa'}
        params = dict(topology=fixed['tpms'], fixed={names[k]: v for k, v in fixed.items() if k != 'tpms'},
                      x_axis=names[key_x], y_axis=names[key_y], metric=key_m, steps=n)
        self._revision += 1
        revision, form = self._revision, self._window._form_revision
        self._btn_run.setEnabled(False)
        self._hint.setText("正在扫描…")

        def current():
            if not isValid(self) or self._window._close_pending or revision != self._revision:
                return False
            self._btn_run.setEnabled(True)
            if form != self._window._form_revision:
                self._invalidate_grid(message="输入已更改，请重新扫描。")
                return False
            return True

        def received(result):
            if not current():
                return
            self._grid_params = dict(xs=np.asarray(result['xs']), ys=np.asarray(result['ys']),
                                     grid=np.asarray(result['grid'], dtype=float), key_x=key_x,
                                     key_y=key_y, key_m=key_m, fixed=fixed)
            self._plot()
            self._hint.setText(result['scope_note'])
            if count := result['failure_count']:
                self._window.dialogs.notify(
                    f"参数扫描有 {count}/{n * n} 个点失败（以空白显示）：{result['first_failure']}",
                    kind="warn", duration_ms=8000)

        def failed(error):
            if current():
                self._invalidate_grid(message=error['message'])
                self._hint.setText(error['message'])

        self._window.worker_link.call('design.sensitivity_sweep', params, received, failed)

    def _plot(self):
        if self._grid_params is None:
            return
        gp = self._grid_params
        xs = gp['xs']; ys = gp['ys']; grid = gp['grid']
        key_x = gp['key_x']; key_y = gp['key_y']; key_m = gp['key_m']

        t = get_theme()
        fig = self._canvas.fig
        fig.clear()
        fig.patch.set_facecolor(t['fig_bg'])
        ax = fig.add_subplot(111)
        self._grid_axes = ax
        ax.set_facecolor(t['ax_bg'])

        im = ax.pcolormesh(xs, ys, grid, shading='nearest', cmap=resolve_cmap('design'))
        try:
            levels = np.linspace(np.nanmin(grid), np.nanmax(grid), 8)
            ax.contour(xs, ys, grid, levels=levels, colors='white',
                       alpha=0.35, linewidths=0.6)
        except Exception:
            pass

        label_map = {k: (lbl, unit) for k, lbl, unit, *_ in SWEEP_PARAMS}
        m_map = {k: (lbl, unit) for k, lbl, unit in METRICS}
        x_lbl, x_unit = label_map.get(key_x, (key_x, ''))
        y_lbl, y_unit = label_map.get(key_y, (key_y, ''))
        m_lbl, m_unit = m_map.get(key_m, (key_m, ''))
        ax.set_xlabel(f"{x_lbl}  [{x_unit}]", fontsize=10,
                      color=t['ax_text'])
        ax.set_ylabel(f"{y_lbl}  [{y_unit}]", fontsize=10,
                      color=t['ax_text'])
        ax.set_title(f"Air sensitivity — {m_lbl}\nPressure loss: CFD baseline", fontsize=12,
                     color=t['ax_text'], loc='left', pad=6)
        ax.tick_params(colors=t['ax_text'], labelsize=9)
        for sp in ax.spines.values():
            sp.set_edgecolor(t['ax_spine'])
        cb = fig.colorbar(im, ax=ax)
        cb.set_label(f"{m_lbl}  [{m_unit}]", fontsize=9,
                      color=t['ax_text'])
        cb.ax.tick_params(colors=t['ax_text'], labelsize=8)
        cb.outline.set_edgecolor(t['ax_spine'])
        fig.subplots_adjust(left=0.10, right=0.92, top=0.92, bottom=0.10)
        self._canvas.draw()

    def _on_click(self, event):
        if (self._grid_params is None or event.inaxes is None
                or event.inaxes is not getattr(self, '_grid_axes', None)):
            return
        gp = self._grid_params
        xs = gp['xs']; ys = gp['ys']
        x_click = event.xdata; y_click = event.ydata
        if x_click is None or y_click is None:
            return
        i = int(np.argmin(np.abs(xs - x_click)))
        j = int(np.argmin(np.abs(ys - y_click)))
        if not np.isfinite(gp['grid'][j, i]):
            return
        from .window_config import _parse_fluid_label
        try:
            if _parse_fluid_label(self._window.combo_fluidA) != 'air':
                raise ValueError("Fluid A must be Air.")
            if self._collect_fixed_params((gp['key_x'], gp['key_y'])) != gp['fixed']:
                raise ValueError("Fixed inputs changed — click ‘Run sweep’.")
        except ValueError as exc:
            self._invalidate_grid(message=str(exc))
            self._hint.setText(f"Cannot load: {exc} " + SCOPE_NOTE)
            return
        vx = float(xs[i]); vy = float(ys[j])
        self._window.case_files.invalidate_results_for_preset_load()
        # Write the picked params into the matching left-panel fields.
        attr_map = {'L_cell': 'le_Lcell', 't': 'le_t', 'u_A': 'le_uA'}
        for key, val in ((gp['key_x'], vx), (gp['key_y'], vy)):
            attr = attr_map.get(key)
            if attr is None:
                continue
            le = getattr(self._window, attr, None)
            if le is not None:
                le.setText(f"{val:.4g}")
                # Emit editingFinished so the programmatic change is
                # captured by the global Undo stack (which hooks that
                # signal) — Ctrl+Z can then revert a Pareto/heatmap pick.
                try:
                    le.editingFinished.emit()
                except Exception:
                    pass
        self._window.dialogs.notify(
            f"已载入 {gp['key_x']}={vx:.3g}, {gp['key_y']}={vy:.3g}，关闭弹窗后即可计算。",
            kind="info",
            duration_ms=6000,
        )


def open_sensitivity(window):
    dlg = SensitivityDialog(window)
    dlg.exec()
