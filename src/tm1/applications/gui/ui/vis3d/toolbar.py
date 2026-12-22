from __future__ import annotations

from typing import Any, Mapping, Sequence

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QDoubleValidator, QFont, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QFrame, QHBoxLayout, QLabel, QLineEdit, QSizePolicy, QSlider, QWidget

from tm1.applications.gui.ui.theme.symbols import SYM
from tm1.applications.gui.ui.theme.theme import get_theme

GEOMETRY_MODES: tuple[str, ...] = ("simple", "lattice")
DISPLAY_MODES: tuple[str, ...] = ("surface", "slice", "volume")
DETAIL_LEVELS: tuple[str, ...] = ("low", "medium", "high")
CAMERA_PRESETS: tuple[str, ...] = ("xy", "xz", "yz", "iso")

_GEOMETRY_OPTIONS = (("simple", "简化"), ("lattice", "晶格"))
_DISPLAY_OPTIONS = (("surface", "外表面"), ("slice", "截面"), ("volume", "体渲染"))
_DETAIL_OPTIONS = (("low", "低"), ("medium", "中"), ("high", "高"))
_CAMERA_OPTIONS = (("xy", SYM["xy"]), ("xz", SYM["xz"]), ("yz", SYM["yz"]), ("iso", "等轴"))

def _enable_tnum(widget: QWidget) -> None:
    font = widget.font()
    font.setFeature(QFont.Tag("tnum"), 1)
    widget.setFont(font)

def _text_qss(color: str, size: float, weight: int = 400) -> str:
    return f"color: {color}; font-size: {size}px; font-weight: {weight}; background: transparent;"

def _hlay(parent: QWidget, margins: tuple[int, int, int, int] = (0, 0, 0, 0), spacing: int = 0) -> QHBoxLayout:
    lay = QHBoxLayout(parent)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return lay

class _VerticalHairline(QWidget):
    def __init__(self, color_hex: str, height: int = 18, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = QColor(color_hex)
        self.setFixedSize(1, height)
    def set_color(self, color_hex: str) -> None:
        self._color = QColor(color_hex)
        self.update()
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setPen(QPen(self._color, 0.5))
        p.drawLine(QPointF(0.25, 0.0), QPointF(0.25, float(self.height())))
        p.end()

class _SegmentButton(QAbstractButton):
    def __init__(self, key: str, label_text: str, tokens: Mapping[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.key, self._tokens = key, dict(tokens)
        self._selected = self._hovered = False
        self.setAttribute(Qt.WidgetAttribute.WA_AlwaysShowToolTips, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(24)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self._label = QLabel(label_text)
        if "<" in label_text:
            self._label.setTextFormat(Qt.TextFormat.RichText)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        _enable_tnum(self._label)
        _hlay(self, (9, 0, 9, 0)).addWidget(self._label)
        self._update_style()
    def set_selected(self, selected: bool) -> None:
        if self._selected != selected:
            self._selected = selected
            self._update_style()
    def set_option_enabled(self, enabled: bool, tooltip: str = "") -> None:
        self.setEnabled(enabled)
        self.setToolTip(tooltip)
        self.setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor)
        self._update_style()
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens)
        self._update_style()
    def enterEvent(self, event) -> None:
        self._hovered = True; self.update(); super().enterEvent(event)
    def leaveEvent(self, event) -> None:
        self._hovered = False; self.update(); super().leaveEvent(event)
    def sizeHint(self): return self.layout().sizeHint()
    def _update_style(self) -> None:
        t = self._tokens
        color, weight = (t["tert"], 400) if not self.isEnabled() else ((t["fg"], 600) if self._selected else (t["sub"], 400))
        self._label.setStyleSheet(_text_qss(color, 12, weight))
        self.update()
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        if self._selected and self.isEnabled():
            p.setBrush(QColor(self._tokens["seg_on"]))
            p.setPen(QPen(QColor(self._tokens["border"]), 0.5))
            p.drawRoundedRect(rect, 5.0, 5.0)
        elif self._hovered and self.isEnabled():
            p.setBrush(QColor(self._tokens["hover"]))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(rect, 5.0, 5.0)
        p.end()

class _SegmentedGroup(QWidget):
    option_activated = Signal(str)
    def __init__(
        self, prefix: str, options: Sequence[tuple[str, str]], current: str | None, tokens: Mapping[str, Any],
        *, emit_on_reclick: bool = False, parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens, self._current, self._emit_on_reclick = dict(tokens), current, emit_on_reclick
        self._buttons: dict[str, _SegmentButton] = {}
        outer = _hlay(self, spacing=6)
        self._prefix = QLabel(prefix)
        outer.addWidget(self._prefix)
        self._capsule = QFrame()
        self._capsule.setObjectName("volToolbarCap")
        cap_lay = _hlay(self._capsule, (2, 2, 2, 2), 2)
        for key, text in options:
            btn = _SegmentButton(key, text, self._tokens)
            btn.set_selected(key == current)
            btn.clicked.connect(lambda _=False, opt_key=key: self._on_clicked(opt_key))
            cap_lay.addWidget(btn)
            self._buttons[key] = btn
        outer.addWidget(self._capsule)
        self.apply_theme(self._tokens)
    def current(self) -> str | None: return self._current
    def button(self, key: str) -> _SegmentButton: return self._buttons[key]
    def set_current(self, key: str | None) -> None:
        self._current = key
        for opt_key, btn in self._buttons.items():
            btn.set_selected(opt_key == key)
    def set_option_enabled(self, key: str, enabled: bool, tooltip: str = "") -> None:
        self._buttons[key].set_option_enabled(enabled, tooltip)
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens)
        t = self._tokens
        self._prefix.setStyleSheet(_text_qss(t["tert"], 11.5))
        self._capsule.setStyleSheet(f"QFrame#volToolbarCap {{ background: {t['sunken']}; border: none; border-radius: 7px; }}")
        for btn in self._buttons.values():
            btn.apply_theme(t)
    def _on_clicked(self, key: str) -> None:
        if not self._buttons[key].isEnabled() or (key == self._current and not self._emit_on_reclick):
            return
        self.set_current(key)
        self.option_activated.emit(key)

class VolumeToolbar(QFrame):
    geometry_mode_changed = Signal(str)
    display_mode_changed = Signal(str)
    slice_position_changed = Signal(float, float, float)
    opacity_changed = Signal(float)
    detail_level_changed = Signal(str)
    camera_preset_requested = Signal(str)
    layout_changed = Signal()

    def __init__(
        self, *, geometry_mode: str = "simple", display_mode: str = "surface",
        slice_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
        slice_bounds_mm: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
        opacity: float = 0.25, detail_level: str = "medium", camera_preset: str | None = "iso",
        lattice_enabled: bool = True, lattice_disabled_reason: str = "",
        tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._validate_choice(geometry_mode, GEOMETRY_MODES, "geometry_mode")
        self._validate_choice(display_mode, DISPLAY_MODES, "display_mode")
        self._validate_choice(detail_level, DETAIL_LEVELS, "detail_level")
        if camera_preset is not None:
            self._validate_choice(camera_preset, CAMERA_PRESETS, "camera_preset")
        self._tokens: dict[str, Any] = {**get_theme(), **(tokens or {})}
        self._geometry_mode = "simple" if not lattice_enabled and geometry_mode == "lattice" else geometry_mode
        self._display_mode, self._slice_bounds_mm, self._slice_decimals = display_mode, slice_bounds_mm, (1, 1, 1)
        self._slice_xyz_mm, self._opacity = self._clamp_slice(slice_xyz_mm), self._clamp_opacity(opacity)
        self._detail_level, self._lattice_enabled, self._lattice_disabled_reason = detail_level, lattice_enabled, lattice_disabled_reason
        self.setObjectName("volumeToolbar")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        layout = _hlay(self, (10, 5, 10, 5), 8)
        self._geom_group = _SegmentedGroup("几何", _GEOMETRY_OPTIONS, self._geometry_mode, self._tokens)
        self._geom_group.option_activated.connect(self._on_geometry_activated)
        self._display_group = _SegmentedGroup("显示", _DISPLAY_OPTIONS, self._display_mode, self._tokens)
        self._display_group.option_activated.connect(self._on_display_activated)
        self._slice_group = self._build_slice_group()
        self._opacity_group = self._build_opacity_group()
        self._detail_group = _SegmentedGroup("细节", _DETAIL_OPTIONS, self._detail_level, self._tokens)
        self._detail_group.option_activated.connect(self._on_detail_activated)
        self._camera_group = _SegmentedGroup("视角", _CAMERA_OPTIONS, camera_preset, self._tokens, emit_on_reclick=True)
        self._camera_group.option_activated.connect(self._on_camera_activated)
        seps: list[_VerticalHairline] = []
        for idx, grp in enumerate((self._geom_group, self._display_group, self._slice_group, self._opacity_group, self._detail_group, self._camera_group)):
            if idx:
                sep = self._make_sep()
                seps.append(sep)
                layout.addWidget(sep)
            layout.addWidget(grp)
        self._sep_geom, self._sep_display, self._sep_slice, self._sep_opacity, self._sep_detail = seps
        self._separators: tuple[_VerticalHairline, ...] = tuple(seps)
        self.set_lattice_enabled(lattice_enabled, lattice_disabled_reason)
        self.apply_theme(self._tokens)
        self._sync_visibility()

    def geometry_mode(self) -> str: return self._geometry_mode
    def display_mode(self) -> str: return self._display_mode
    def slice_position(self) -> tuple[float, float, float]: return self._slice_xyz_mm
    def opacity(self) -> float: return self._opacity
    def detail_level(self) -> str: return self._detail_level
    def camera_preset(self) -> str | None: return self._camera_group.current()
    def lattice_enabled(self) -> bool: return self._lattice_enabled
    def lattice_disabled_reason(self) -> str: return self._lattice_disabled_reason
    def set_geometry_mode(self, mode: str) -> None:
        self._validate_choice(mode, GEOMETRY_MODES, "geometry_mode")
        if mode == "lattice" and not self._lattice_enabled:
            return
        self._geometry_mode = mode
        self._geom_group.set_current(mode)
        self._sync_visibility()
    def set_display_mode(self, mode: str) -> None:
        self._validate_choice(mode, DISPLAY_MODES, "display_mode")
        self._display_mode = mode
        self._display_group.set_current(mode)
        self._sync_visibility()
    def set_slice_position(self, x_mm: float, y_mm: float, z_mm: float) -> None:
        self._slice_xyz_mm = self._clamp_slice((x_mm, y_mm, z_mm))
        self._write_slice_edits()
    def set_slice_bounds(self, x_bounds: tuple[float, float], y_bounds: tuple[float, float], z_bounds: tuple[float, float]) -> None:
        self._slice_bounds_mm = tuple((float(b[0]), float(b[1])) for b in (x_bounds, y_bounds, z_bounds))
        self._slice_xyz_mm = self._clamp_slice(self._slice_xyz_mm)
        self._write_slice_edits()
    def set_slice_decimals(self, decimals: tuple[int, int, int]) -> None:
        self._slice_decimals = tuple(max(1, min(6, int(d))) for d in decimals)
        for edit, dec in zip(self._slice_edits, self._slice_decimals):
            edit.setValidator(QDoubleValidator(-1e6, 1e6, max(3, dec), edit))
            edit.setFixedWidth(44 if dec <= 1 else (52 if dec == 2 else 60))
        self._write_slice_edits()
        self.updateGeometry(); self.adjustSize(); self.layout_changed.emit()
    def set_opacity(self, value: float) -> None:
        self._opacity = self._clamp_opacity(value)
        pct = int(round(self._opacity * 100))
        self._opacity_slider.blockSignals(True)
        self._opacity_slider.setValue(pct)
        self._opacity_slider.blockSignals(False)
        self._opacity_value_label.setText(f"{pct}%")
    def set_detail_level(self, level: str) -> None:
        self._validate_choice(level, DETAIL_LEVELS, "detail_level")
        self._detail_level = level
        self._detail_group.set_current(level)
    def set_camera_preset(self, preset: str | None) -> None:
        if preset is not None:
            self._validate_choice(preset, CAMERA_PRESETS, "camera_preset")
        self._camera_group.set_current(preset)
    def set_lattice_enabled(self, enabled: bool, reason: str = "") -> None:
        self._lattice_enabled = enabled
        self._lattice_disabled_reason = "" if enabled else reason
        self._geom_group.set_option_enabled("lattice", enabled, tooltip=self._lattice_disabled_reason)
        if not enabled and self._geometry_mode == "lattice":
            self._geometry_mode = "simple"
            self._geom_group.set_current("simple")
            self._sync_visibility()
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens)
        t = self._tokens
        for grp in (self._geom_group, self._display_group, self._detail_group, self._camera_group):
            grp.apply_theme(t)
        for sep in self._separators:
            sep.set_color(t["border"])
        tert_qss, sub_qss = _text_qss(t["tert"], 11.5), _text_qss(t["sub"], 12, 500)
        for lbl in (self._slice_prefix, self._slice_unit, self._opacity_prefix):
            lbl.setStyleSheet(tert_qss)
        for lbl in (*self._slice_axis_labels, self._opacity_value_label):
            lbl.setStyleSheet(sub_qss)
        edit_qss = (
            f"QLineEdit {{ background: {t['canvas']}; border: 1px solid {t['inp_border']}; border-radius: 5px; "
            f"min-height: 24px; max-height: 24px; padding: 0 5px; font-size: 12px; color: {t['fg']}; }} "
            f"QLineEdit:focus {{ border: 1px solid {t['accent']}; }}"
        )
        for edit in self._slice_edits:
            edit.setStyleSheet(edit_qss)
        self._opacity_slider.setStyleSheet(
            f"QSlider::groove:horizontal {{ border: none; height: 4px; background: {t['sunken']}; border-radius: 2px; }}"
            f"QSlider::sub-page:horizontal {{ background: {t['accent']}; border-radius: 2px; }}"
            f"QSlider::add-page:horizontal {{ background: {t['border']}; border-radius: 2px; }}"
            f"QSlider::handle:horizontal {{ background: {t['popover']}; border: 1.5px solid {t['accent']}; "
            f"width: 11px; height: 11px; margin: -4.5px 0; border-radius: 6.5px; }}"
        )
        self.update()
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(self._tokens["popover"]))
        p.setPen(QPen(QColor(self._tokens["border"]), 0.5))
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0), 9.0, 9.0)
        p.end()
    def _make_sep(self) -> _VerticalHairline: return _VerticalHairline(self._tokens["border"], height=18)
    def _build_slice_group(self) -> QWidget:
        box = QWidget()
        lay = _hlay(box, spacing=5)
        self._slice_prefix = QLabel("截面")
        lay.addWidget(self._slice_prefix)
        lay.addSpacing(2)
        self._slice_axis_labels, self._slice_edits = [], []
        for idx, axis_key in enumerate(("x", "y", "z")):
            lbl = QLabel(SYM[axis_key])
            lbl.setTextFormat(Qt.TextFormat.RichText)
            self._slice_axis_labels.append(lbl)
            lay.addWidget(lbl)
            edit = QLineEdit(f"{self._slice_xyz_mm[idx]:.{self._slice_decimals[idx]}f}")
            edit.setObjectName(f"sliceInput_{axis_key}")
            edit.setFixedWidth(44)
            edit.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            edit.setValidator(QDoubleValidator(-1e6, 1e6, 3, edit))
            _enable_tnum(edit)
            edit.editingFinished.connect(lambda axis_idx=idx: self._on_slice_axis_edited(axis_idx))
            self._slice_edits.append(edit)
            lay.addWidget(edit)
            if idx < 2:
                lay.addSpacing(2)
        self._slice_unit = QLabel("mm")
        lay.addWidget(self._slice_unit)
        return box
    def _build_opacity_group(self) -> QWidget:
        box = QWidget()
        lay = _hlay(box, spacing=7)
        self._opacity_prefix = QLabel("不透明度")
        lay.addWidget(self._opacity_prefix)
        pct = int(round(self._opacity * 100))
        self._opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setObjectName("volumeOpacitySlider")
        self._opacity_slider.setRange(0, 100)
        self._opacity_slider.setValue(pct)
        self._opacity_slider.setFixedSize(84, 20)
        self._opacity_slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self._opacity_slider.valueChanged.connect(self._on_opacity_slider_changed)
        lay.addWidget(self._opacity_slider)
        self._opacity_value_label = QLabel(f"{pct}%")
        self._opacity_value_label.setFixedWidth(32)
        self._opacity_value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        _enable_tnum(self._opacity_value_label)
        lay.addWidget(self._opacity_value_label)
        return box
    def _sync_visibility(self) -> None:
        is_simple = self._geometry_mode == "simple"
        for grp, sep, vis in (
            (self._display_group, self._sep_display, is_simple),
            (self._slice_group, self._sep_slice, is_simple and self._display_mode == "slice"),
            (self._opacity_group, self._sep_opacity, is_simple and self._display_mode == "volume"),
            (self._detail_group, self._sep_detail, not is_simple),
        ):
            grp.setVisible(vis); sep.setVisible(vis)
        self.updateGeometry(); self.adjustSize(); self.layout_changed.emit()
    def _on_geometry_activated(self, mode: str) -> None:
        self._geometry_mode = mode; self._sync_visibility(); self.geometry_mode_changed.emit(mode)
    def _on_display_activated(self, mode: str) -> None:
        self._display_mode = mode; self._sync_visibility(); self.display_mode_changed.emit(mode)
    def _on_detail_activated(self, level: str) -> None:
        self._detail_level = level; self.detail_level_changed.emit(level)
    def _on_camera_activated(self, preset: str) -> None: self.camera_preset_requested.emit(preset)
    def _on_slice_axis_edited(self, axis_idx: int) -> None:
        try:
            value = float(self._slice_edits[axis_idx].text())
        except ValueError:
            self._write_slice_edits(); return
        vals = list(self._slice_xyz_mm)
        if self._slice_bounds_mm is not None:
            lo, hi = self._slice_bounds_mm[axis_idx]
            value = max(lo, min(hi, value))
        vals[axis_idx] = value
        updated = (vals[0], vals[1], vals[2])
        changed = updated != self._slice_xyz_mm
        self._slice_xyz_mm = updated
        self._write_slice_edits()
        if changed:
            self.slice_position_changed.emit(*updated)
    def _on_opacity_slider_changed(self, pct: int) -> None:
        self._opacity = self._clamp_opacity(pct / 100.0)
        self._opacity_value_label.setText(f"{pct}%")
        self.opacity_changed.emit(self._opacity)
    def _write_slice_edits(self) -> None:
        for edit, val, dec in zip(self._slice_edits, self._slice_xyz_mm, self._slice_decimals):
            edit.blockSignals(True); edit.setText(f"{val:.{dec}f}"); edit.blockSignals(False)
    def _clamp_slice(self, xyz: tuple[float, float, float]) -> tuple[float, float, float]:
        vals = [float(v) for v in xyz]
        if self._slice_bounds_mm is not None:
            for idx, (lo, hi) in enumerate(self._slice_bounds_mm):
                vals[idx] = max(lo, min(hi, vals[idx]))
        return (vals[0], vals[1], vals[2])
    @staticmethod
    def _clamp_opacity(value: float) -> float: return max(0.0, min(1.0, float(value)))
    @staticmethod
    def _validate_choice(value: str, allowed: tuple[str, ...], name: str) -> None:
        if value not in allowed:
            raise ValueError(f"Unsupported {name} {value!r}; expected one of {allowed}")
