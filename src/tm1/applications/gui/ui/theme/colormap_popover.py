from __future__ import annotations

from math import isfinite
from typing import Any, Callable, Mapping, Sequence

import matplotlib as mpl
from PySide6.QtCore import QByteArray, QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QDoubleValidator, QFont, QIcon, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractButton, QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from tm1.applications.gui.ui.theme.theme import RADIUS_BTN, get_theme

POPOVER_WIDTH = 298
CURATED_COLORMAPS: tuple[str, ...] = ("coolwarm", "turbo", "viridis", "cividis")
_RANGE_MODE_OPTIONS: tuple[tuple[str, str], ...] = (("global", "全场"), ("local", "截面"), ("custom", "自定义"))
_ICON_PATHS: dict[str, str] = {
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "scale": '<path d="M3 17h18M6 17V7M12 17V4M18 17v-7"/>',
    "reset": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
}

def _hidpi_pixmap(w: int, h: int, draw: Callable[[QPainter], None]) -> QPixmap:
    pm = QPixmap(w * 3, h * 3)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    draw(p)
    p.end()
    pm.setDevicePixelRatio(3)
    return pm

def _render_icon(name: str, color: str, size: int = 15, stroke: float = 1.55) -> QIcon:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round">{_ICON_PATHS[name]}</svg>'
    )
    return QIcon(_hidpi_pixmap(size, size, QSvgRenderer(QByteArray(svg.encode())).render))

def _cmap_swatch_pixmap(name: str, width: int = 92, height: int = 12) -> QPixmap:
    cmap = mpl.colormaps[name]
    def _draw(p: QPainter) -> None:
        grad = QLinearGradient(0.0, 0.0, float(width * 3), 0.0)
        for i in range(33):
            r, g, b, _ = cmap(i / 32)
            grad.setColorAt(i / 32, QColor.fromRgbF(r, g, b))
        p.setBrush(QBrush(grad))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(0, 0, width * 3, height * 3, 9, 9)
    return _hidpi_pixmap(width, height, _draw)

def _lbl(text: str, color: str, size: float = 12, weight: int = 400, *, pass_mouse: bool = False) -> QLabel:
    lab = QLabel(text)
    if pass_mouse:
        lab.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    lab.setStyleSheet(f"color: {color}; font-size: {size}px; font-weight: {weight}; background: transparent;")
    return lab

def _pm_lbl(pixmap: QPixmap, w: int, h: int, *, pass_mouse: bool = False) -> QLabel:
    lab = QLabel()
    if pass_mouse:
        lab.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    lab.setPixmap(pixmap)
    lab.setFixedSize(w, h)
    lab.setStyleSheet("background: transparent;")
    return lab

def _row_frame(height: int, margins: tuple[int, int, int, int], spacing: int) -> tuple[QFrame, QHBoxLayout]:
    row = QFrame()
    row.setFixedHeight(height)
    row.setStyleSheet("background: transparent; border: none;")
    hl = QHBoxLayout(row)
    hl.setContentsMargins(*margins)
    hl.setSpacing(spacing)
    return row, hl

class _Hairline(QWidget):
    def __init__(self, color_hex: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = QColor(color_hex)
        self.setFixedHeight(1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setPen(QPen(self._color, 0.5))
        p.drawLine(QPointF(0.0, 0.25), QPointF(float(self.width()), 0.25))
        p.end()

class ToggleSwitch(QAbstractButton):
    def __init__(self, checked: bool = False, tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = {**get_theme(), **(tokens or {})}
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(34, 20)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens)
        self.update()
    def sizeHint(self) -> QSize: return QSize(34, 20)
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(self._tokens["accent" if self.isChecked() else "inp_border"]))
        p.drawRoundedRect(QRectF(0.0, 0.0, 34.0, 20.0), 10.0, 10.0)
        p.setBrush(QColor(self._tokens["switch_thumb"]))
        p.drawEllipse(QPointF(24.0 if self.isChecked() else 10.0, 10.0), 8.0, 8.0)
        p.end()

class ColormapPopover(QFrame):
    colormap_selected = Signal(str)
    sync_temp_scale_changed = Signal(bool)
    shared_pressure_scale_changed = Signal(bool)
    range_mode_changed = Signal(str)
    custom_range_changed = Signal(float, float)
    reset_requested = Signal()

    def __init__(
        self, quantity_label: str = "温度", current_colormap: str = "coolwarm", *,
        colormaps: Sequence[str] = CURATED_COLORMAPS, sync_temp_scale: bool = True,
        shared_pressure_scale: bool = True, tokens: Mapping[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = {**get_theme(), **(tokens or {})}
        self._quantity_label, self._colormaps, self._current_colormap = quantity_label, tuple(colormaps), current_colormap
        self._sync_temp_scale, self._shared_pressure_scale = sync_temp_scale, shared_pressure_scale
        self._show_range_controls, self._range_mode, self._custom_range, self._unit_label = False, "global", (0.0, 1.0), ""
        self._range_mode_btns: dict[str, QPushButton] = {}
        self._range_min_edit = self._range_max_edit = self._range_unit_label = self._reset_btn = None
        self.setObjectName("colormapPopover")
        self.setFixedWidth(POPOVER_WIDTH)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(6, 6, 6, 6)
        self._layout.setSpacing(1)
        self._rebuild()

    def current_colormap(self) -> str: return self._current_colormap
    def sync_temp_scale(self) -> bool: return self._sync_temp_scale
    def shared_pressure_scale(self) -> bool: return self._shared_pressure_scale
    def range_mode(self) -> str: return self._range_mode
    def _set_and_rebuild(self, attr: str, value: Any) -> None:
        setattr(self, attr, value)
        self._rebuild()
    def set_colormap(self, name: str) -> None: self._set_and_rebuild("_current_colormap", name)
    def set_quantity_label(self, label: str) -> None: self._set_and_rebuild("_quantity_label", label)
    def set_sync_temp_scale(self, enabled: bool) -> None: self._set_and_rebuild("_sync_temp_scale", enabled)
    def set_shared_pressure_scale(self, enabled: bool) -> None: self._set_and_rebuild("_shared_pressure_scale", enabled)
    def set_range_controls(self, *, visible: bool, mode: str = "global", limits: tuple[float, float] = (0.0, 1.0), unit: str = "") -> None:
        self._show_range_controls, self._range_mode = bool(visible), mode
        self._custom_range, self._unit_label = (float(limits[0]), float(limits[1])), unit
        self._rebuild()
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens)
        self._rebuild()
    def popup_below(self, anchor: QWidget, offset_y: int = 6) -> None:
        self.setWindowFlags(Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.adjustSize()
        self.move(anchor.mapToGlobal(QPoint(anchor.width() - self.width(), anchor.height() + offset_y)))
        self.show()
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(self._tokens["popover"]))
        p.setPen(QPen(QColor(self._tokens["border_strong"]), 0.5))
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0), 11.0, 11.0)
        p.end()
    def _clear_layout(self) -> None:
        while self._layout.count():
            w = self._layout.takeAt(0).widget()
            if w is not None:
                w.hide(); w.setParent(None); w.deleteLater()
    def _add_group(self, title: str) -> None:
        lab = _lbl(title, self._tokens["tert"], 11, 600)
        lab.setContentsMargins(10, 7, 10, 3)
        self._layout.addWidget(lab)
    def _add_separator(self) -> None:
        wrap = QWidget()
        wrap.setStyleSheet("background: transparent;")
        vl = QVBoxLayout(wrap)
        vl.setContentsMargins(4, 4, 4, 4)
        vl.addWidget(_Hairline(self._tokens["border"]))
        self._layout.addWidget(wrap)
    def _menu_btn(self, spacing: int) -> tuple[QPushButton, QHBoxLayout]:
        btn = QPushButton()
        btn.setFixedHeight(32)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; border-radius: 7px; text-align: left; }"
            f"QPushButton:hover {{ background: {self._tokens['row_hover']}; }}"
        )
        hl = QHBoxLayout(btn)
        hl.setContentsMargins(10, 0, 10, 0)
        hl.setSpacing(spacing)
        return btn, hl
    def _on_cmap_clicked(self, name: str) -> None:
        self._current_colormap = name; self._rebuild(); self.colormap_selected.emit(name)
    def _on_sync_temp_toggled(self, checked: bool) -> None:
        self._sync_temp_scale = checked; self.sync_temp_scale_changed.emit(checked)
    def _on_shared_pressure_toggled(self, checked: bool) -> None:
        self._shared_pressure_scale = checked; self.shared_pressure_scale_changed.emit(checked)
    def _on_reset_clicked(self) -> None: self.reset_requested.emit()
    def _on_range_mode_clicked(self, mode: str) -> None:
        if mode != self._range_mode:
            self._range_mode = mode; self._rebuild(); self.range_mode_changed.emit(mode)
    def _on_custom_range_edited(self) -> None:
        if self._range_min_edit is None or self._range_max_edit is None:
            return
        try:
            lo, hi = float(self._range_min_edit.text()), float(self._range_max_edit.text())
        except ValueError:
            self._write_custom_range_edits(); return
        if isfinite(lo) and isfinite(hi) and hi > lo:
            self._custom_range = (lo, hi); self._write_custom_range_edits(); self.custom_range_changed.emit(lo, hi)
        else:
            self._write_custom_range_edits()
    def _write_custom_range_edits(self) -> None:
        if self._range_min_edit is None or self._range_max_edit is None:
            return
        for edit, val in ((self._range_min_edit, self._custom_range[0]), (self._range_max_edit, self._custom_range[1])):
            edit.blockSignals(True); edit.setText(f"{val:.6g}"); edit.blockSignals(False)
    def _add_range_mode_row(self) -> None:
        t = self._tokens
        row, hl = _row_frame(34, (10, 0, 8, 0), 8)
        hl.addWidget(_lbl("范围", t["fg"]))
        hl.addStretch(1)
        seg = QFrame()
        seg.setStyleSheet(f"QFrame {{ background: {t['sunken']}; border: none; border-radius: {RADIUS_BTN}px; }}")
        sl = QHBoxLayout(seg)
        sl.setContentsMargins(2, 2, 2, 2)
        sl.setSpacing(2)
        on_qss = f"QPushButton {{ background: {t['seg_on']}; color: {t['fg']}; border: 1px solid {t['border']}; border-radius: 5px; padding: 0 8px; font-size: 12px; font-weight: 600; }}"
        off_qss = f"QPushButton {{ background: transparent; color: {t['sub']}; border: none; border-radius: 5px; padding: 0 8px; font-size: 12px; font-weight: 400; }} QPushButton:hover {{ color: {t['fg']}; }}"
        for key, text in _RANGE_MODE_OPTIONS:
            btn = QPushButton(text)
            btn.setObjectName(f"rangeMode_{key}")
            btn.setFixedHeight(22)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(on_qss if key == self._range_mode else off_qss)
            btn.clicked.connect(lambda _=False, mode_key=key: self._on_range_mode_clicked(mode_key))
            sl.addWidget(btn)
            self._range_mode_btns[key] = btn
        hl.addWidget(seg)
        self._layout.addWidget(row)
    def _add_custom_range_row(self) -> None:
        t = self._tokens
        row, hl = _row_frame(32, (10, 0, 8, 2), 6)
        edit_qss = (
            f"QLineEdit {{ background: {t['canvas']}; border: 1px solid {t['inp_border']}; border-radius: 5px; "
            f"min-height: 24px; max-height: 24px; padding: 0 6px; font-size: 12px; color: {t['fg']}; }} "
            f"QLineEdit:focus {{ border: 1px solid {t['accent']}; }}"
        )
        def _make_edit(name: str, val: float) -> QLineEdit:
            edit = QLineEdit(f"{val:.6g}")
            edit.setObjectName(name)
            edit.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            edit.setValidator(QDoubleValidator(-1e12, 1e12, 6, edit))
            font = edit.font(); font.setFeature(QFont.Tag("tnum"), 1); edit.setFont(font)
            edit.setStyleSheet(edit_qss)
            edit.editingFinished.connect(self._on_custom_range_edited)
            return edit
        self._range_min_edit, self._range_max_edit = _make_edit("rangeMinInput", self._custom_range[0]), _make_edit("rangeMaxInput", self._custom_range[1])
        hl.addWidget(self._range_min_edit, 1); hl.addWidget(_lbl("–", t["tert"])); hl.addWidget(self._range_max_edit, 1)
        if self._unit_label:
            self._range_unit_label = _lbl(self._unit_label, t["tert"], 11.5)
            hl.addWidget(self._range_unit_label)
        self._layout.addWidget(row)
    def _add_toggle_row(self, text: str, checked: bool, slot) -> None:
        t = self._tokens
        row, hl = _row_frame(36, (10, 0, 8, 0), 9)
        hl.addWidget(_pm_lbl(_render_icon("scale", t["sub"], 15).pixmap(QSize(15, 15)), 15, 15))
        hl.addWidget(_lbl(text, t["fg"]))
        hl.addStretch(1)
        sw = ToggleSwitch(checked=checked, tokens=t)
        sw.toggled.connect(slot)
        hl.addWidget(sw)
        self._layout.addWidget(row)
    def _rebuild(self) -> None:
        self._clear_layout()
        self._range_mode_btns = {}
        self._range_min_edit = self._range_max_edit = self._range_unit_label = self._reset_btn = None
        t = self._tokens
        self._add_group(f"色阶 · {self._quantity_label}" if self._quantity_label else "色阶")
        for name in self._colormaps:
            selected = name == self._current_colormap
            btn, hl = self._menu_btn(12)
            hl.addWidget(_pm_lbl(_cmap_swatch_pixmap(name), 92, 12, pass_mouse=True))
            hl.addWidget(_lbl(name, t["fg"], weight=600 if selected else 400, pass_mouse=True))
            hl.addStretch(1)
            if selected:
                hl.addWidget(_pm_lbl(_render_icon("check", t["accent_fg"], 14, 1.9).pixmap(QSize(14, 14)), 14, 14, pass_mouse=True))
            btn.clicked.connect(lambda _=False, cmap_name=name: self._on_cmap_clicked(cmap_name))
            self._layout.addWidget(btn)
        self._add_separator()
        self._add_group("范围")
        self._add_toggle_row("各相使用相同温标", self._sync_temp_scale, self._on_sync_temp_toggled)
        self._add_toggle_row("压力共用色阶", self._shared_pressure_scale, self._on_shared_pressure_toggled)
        if self._show_range_controls:
            self._add_range_mode_row()
            if self._range_mode == "custom":
                self._add_custom_range_row()
        self._add_separator()
        reset_btn, rhl = self._menu_btn(9)
        rhl.addWidget(_pm_lbl(_render_icon("reset", t["sub"], 15).pixmap(QSize(15, 15)), 15, 15, pass_mouse=True))
        rhl.addWidget(_lbl("恢复默认色阶", t["fg"], pass_mouse=True))
        rhl.addStretch(1)
        reset_btn.clicked.connect(self._on_reset_clicked)
        self._reset_btn = reset_btn
        self._layout.addWidget(reset_btn)
        self.adjustSize()
        self.update()
