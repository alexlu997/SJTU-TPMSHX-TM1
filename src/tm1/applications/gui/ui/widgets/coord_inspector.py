from __future__ import annotations
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QDockWidget, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)
from tm1.data_types.validator import kelvin_to_display
from tm1.postprocess.result_display import RESULT_FIELD_SPECS
from tm1.applications.gui.ui.plotting.matplotlib_canvas import cell_index_mm
from tm1.applications.gui.ui.theme.theme import get_theme

_PROBE_FORMATS = {'temperature': '{:.2f}', 'speed': '{:.3f}', 'pressure': '{:.3f}', 'design': '{:.3f}'}

def _spec_entry(key):
    s = RESULT_FIELD_SPECS[key]
    return (s.key, s.symbol, s.display_unit, s.display_scale, '{:.2f}' if key == 'L_mm' else _PROBE_FORMATS[s.quantity])

_FIELD_TABLE = [
    *(_spec_entry(k) for k in ('Ta', 'Tb', 'Ts')),
    *((f'{c}cA', f'{c}_A', 'm/s', 1.0, '{:.4f}') for c in 'uvw'), _spec_entry('vmag_A'),
    *((f'{c}cB', f'{c}_B', 'm/s', 1.0, '{:.4f}') for c in 'uvw'),
    *(_spec_entry(k) for k in ('vmag_B', 'P_fA', 'P_fB', 'L_mm', 't_mm')),
]

def _grid_ij(r, x_mm, y_mm):
    N_x, N_y, L, H = int(r.get('N_x', 0)), int(r.get('N_y', 0)), float(r.get('L', 0.0)), float(r.get('H', 0.0))
    if N_x <= 0 or N_y <= 0 or L <= 0 or H <= 0: return None
    return (cell_index_mm(x_mm, r.get('dx_arr', np.full(N_x, L / N_x))),
            cell_index_mm(y_mm, r.get('dy_arr', np.full(N_y, H / N_y))))

def _resolve_fields(window, x_mm, y_mm, *, fields=None):
    r = _display_fields(window) if fields is None else fields
    if r is None or (ij := _grid_ij(r, x_mm, y_mm)) is None: return []
    i, j = ij
    out = [('x', f"{x_mm:.2f}", 'mm'), ('y', f"{y_mm:.2f}", 'mm'), ('(i,j)', f"({i},{j})", '')]
    if window.cache.get_result('3d') is not None:
        dz = np.asarray(r['dz'])
        k = min(getattr(window, '_slice_index', len(dz) // 2), len(dz) - 1)
        out.append(('z', f"{(np.cumsum(dz) - dz / 2)[k] * 1000.:.2f}", 'mm'))
    want_C = getattr(window, '_temp_unit', 'K') == 'C'
    for key, label, unit, scale, fmt in _FIELD_TABLE:
        if (field := r.get(key)) is None: continue
        try:
            arr = np.asarray(field)
            if arr.ndim == 2: v = float(arr[i, j]) * scale
            elif arr.ndim == 3: v = float(arr[i, j, min(getattr(window, '_slice_index', arr.shape[2] // 2), arr.shape[2] - 1)]) * scale
            else: continue
            if unit == 'K' and want_C: v, unit = kelvin_to_display(v, 'C'), '°C'
            out.append((label, fmt.format(v), unit))
        except Exception: continue
    za = r.get('za') or {}
    for z_key, z_lbl, z_unit, z_fmt in (('eps_arr', 'ε', '', '{:.4f}'), ('L_field', 'L', 'mm', '{:.2f}'), ('t_field', 't', 'mm', '{:.3f}')):
        if (arr := za.get(z_key)) is not None:
            try:
                if (a := np.asarray(arr)).ndim == 2: out.append((z_lbl, z_fmt.format(float(a[i, j])), z_unit))
            except Exception: continue
    return out

def _display_fields(window):
    res3 = window.cache.get_result('3d')
    mode, result = ('3d', res3) if res3 is not None else ('2d', window.cache.get_result('2d'))
    insp = getattr(window, '_coord_inspector', None)
    if result is None:
        if insp is not None: insp._full_fields_cache = None
        return None
    if (rfile := window.cache.result_file(mode)) is not None:
        ckey = (window.cache.source_result_id(mode), rfile)
        cached = insp._full_fields_cache if insp is not None else None
        if cached is not None and cached[0] == ckey: f = cached[1]
        else:
            f = window.cache.load_all_fields(mode)
            if insp is not None and insp.isVisible(): insp._full_fields_cache = (ckey, f)
    else:
        f = result.fields
    return f if mode == '2d' else {**f, 'N_x': len(f['dx']), 'N_y': len(f['dy']), 'L': f['Lx'], 'H': f['Ly'], 'dx_arr': f['dx'], 'dy_arr': f['dy']}

def _lbl(text: str, css: str, *, width: int | None = None, wrap: bool = False, align=None) -> QLabel:
    w = QLabel(text); w.setStyleSheet(css)
    if width is not None: w.setFixedWidth(width)
    if wrap: w.setWordWrap(True)
    if align is not None: w.setAlignment(align)
    return w

class CoordInspector(QDockWidget):
    _last_ij: tuple | None = None

    def __init__(self, window):
        super().__init__("Coordinate Inspector — Cell values", window)
        self.setObjectName("CoordInspector")
        self._window, self._pinned = window, False
        self.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)
        self.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable
                         | QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        t = get_theme()
        surface, border, sub = t.get('surface_raised', t['card_bg']), t.get('border_subtle', t['card_border']), t.get('sub_fg', t['fg'])
        root = QWidget(); root.setStyleSheet(f"background:{surface}; color:{t['fg']};border-left:1px solid {border};")
        v = QVBoxLayout(root); v.setContentsMargins(12, 10, 12, 10); v.setSpacing(10)

        header = QHBoxLayout(); header.setSpacing(6)
        title = _lbl("Cell values", f"color:{t['fg']}; font-size:11pt; font-weight:700;background:transparent; border:none; letter-spacing:0.3px;")
        self._status = QLabel(); self._on_pin_toggled(False)
        btn_pin = QPushButton("📌"); btn_pin.setFixedSize(26, 26); btn_pin.setCheckable(True)
        btn_pin.setToolTip("Pin the current reading so the cursor can sweep to a second point for comparison")
        accent = t.get('accent_primary', '#3B82F6')
        btn_pin.setStyleSheet(
            f"QPushButton{{background:transparent; border:1px solid {border};border-radius:4px; color:{t['fg']}; font-size:11pt;}}"
            f"QPushButton:checked{{background:{accent};color:white; border-color:{accent};}}"
            f"QPushButton:hover{{border-color:{t.get('combo_hover_border', border)};}}"
        )
        btn_pin.toggled.connect(self._on_pin_toggled)
        header.addWidget(title); header.addStretch(1); header.addWidget(self._status); header.addWidget(btn_pin)
        v.addLayout(header)

        line = QFrame(); line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet(f"background:{border}; max-height:1px; border:none;"); v.addWidget(line)

        self._readout_host = QWidget(); self._readout_host.setStyleSheet("background:transparent;")
        self._readout_layout = QVBoxLayout(self._readout_host)
        self._readout_layout.setContentsMargins(0, 0, 0, 0); self._readout_layout.setSpacing(4)
        v.addWidget(self._readout_host, 1)
        self._empty_lbl = _lbl("Hover a contour plot after a successful Compute to see field values here.",
                               f"color:{sub}; font-size:9pt; font-style:italic;background:transparent; border:none;", wrap=True)
        self._readout_layout.addWidget(self._empty_lbl)

        footer = QHBoxLayout(); footer.setSpacing(6)
        btn_copy = QPushButton("Copy all"); btn_copy.setFixedHeight(26)
        btn_copy.setStyleSheet(
            f"QPushButton{{background:transparent; color:{t['fg']};border:1px solid {border}; border-radius:4px;padding:4px 10px; font-size:9pt;}}"
            f"QPushButton:hover{{background:{t.get('scroll_bg', '#eee')};}}"
        )
        btn_copy.clicked.connect(self._copy_all)
        footer.addWidget(btn_copy); footer.addStretch(1); v.addLayout(footer)
        self.setWidget(root); self.setMinimumWidth(240)
        root.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.MinimumExpanding)
        self._last_rows: list[tuple[str, str, str]] = []; self._full_fields_cache = None

    def hideEvent(self, event):
        self._full_fields_cache = None; super().hideEvent(event)

    def update_from_event(self, event):
        if self._pinned or event.inaxes is None or event.xdata is None or event.ydata is None: return
        r = _display_fields(self._window) or {}
        if (cell := _grid_ij(r, event.xdata, event.ydata)) is not None:
            src = self._window.cache.get_result('3d')
            ij = (id(src) if src is not None else id(r), getattr(self._window, '_slice_index', None), getattr(self._window, '_temp_unit', 'K'), *cell)
            if ij == self._last_ij: return
            self._last_ij = ij
        if (rows := _resolve_fields(self._window, float(event.xdata), float(event.ydata))): self._render_rows(rows)

    def _on_pin_toggled(self, checked):
        self._pinned = bool(checked); t = get_theme()
        color = t.get('search_hl', '#F59E0B') if self._pinned else t.get('accent_green', '#22C55E')
        self._status.setText("◉ Pinned" if self._pinned else "● Live")
        self._status.setStyleSheet(f"color:{color}; font-size:9pt; font-weight:600; background:transparent; border:none; padding:2px 0;")

    def _clear_rows(self):
        while self._readout_layout.count():
            if (w := self._readout_layout.takeAt(0).widget()) is not None: w.deleteLater()

    def _render_rows(self, rows):
        self._last_rows = list(rows); self._clear_rows()
        t = get_theme(); sub = t.get('sub_fg', t['fg'])
        lbl_css = f"color:{sub}; font-size:9pt; font-weight:600;letter-spacing:0.2px; background:transparent; border:none;"
        val_css = f"color:{t['fg']}; font-size:10pt; font-weight:700;font-family:'Fira Code','Consolas',monospace;background:transparent; border:none;"
        unit_css = f"color:{sub}; font-size:8pt;background:transparent; border:none;"
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for label, value, unit in rows:
            holder = QWidget(); holder.setStyleSheet("background:transparent;")
            row = QHBoxLayout(holder); row.setContentsMargins(0, 0, 0, 0); row.setSpacing(6)
            row.addWidget(_lbl(label, lbl_css, width=60))
            row.addWidget(_lbl(value, val_css, align=right), 1)
            row.addWidget(_lbl(unit, unit_css, width=36))
            self._readout_layout.addWidget(holder)
        self._readout_layout.addStretch(1)

    def _copy_all(self):
        if not self._last_rows: return
        QApplication.clipboard().setText("\n".join(f"{l:<10s} {v:>12s}  {u}" for l, v, u in self._last_rows))
        self._window.dialogs.notify("已复制坐标探针读数到剪贴板。", kind="success", duration_ms=3000)

def install_coord_inspector(window):
    dock = CoordInspector(window)
    window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock); dock.hide()
    window._coord_inspector = dock
    _toggle = lambda: dock.hide() if dock.isVisible() else (dock.show(), dock.raise_())
    sh = QShortcut(QKeySequence("Ctrl+I"), window); sh.activated.connect(_toggle)
    window._coord_inspector_shortcut, window._toggle_coord_inspector = sh, _toggle
