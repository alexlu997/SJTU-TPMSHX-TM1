from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from PySide6.QtCore import QByteArray, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QFrame, QGraphicsDropShadowEffect, QGridLayout,
    QHBoxLayout, QLabel, QLayout, QPushButton, QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

from tm1.applications.gui.ui.theme.symbols import SYM, val_unit
from tm1.applications.gui.ui.theme.theme import get_theme

_FIELD_WIDTH_DESKTOP = 168
_FIELD_WIDTH_COMPACT = 150
_FRONT_COLUMN_WIDTHS = (28, 60, 72)
_TRACK_MIN_WIDTH = 12
_ONE_LINE_PROBE = 4096

_STATUS_COLOR_KEY = {"ok": "ok", "warn": "warn", "err": "err", "run": "accent_fg", "idle": "tert"}
_TAG_LABELS = {"min-V": "最小体积", "min-wt": "最轻", "min-dP": "最小压损"}
_ICON_PATHS = {
    "upload": '<path d="M12 3v12"/><path d="m17 8-5-5-5 5"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>',
    "download": '<path d="M12 15V3"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/>',
    "chevr": '<path d="m9 18 6-6-6-6"/>',
}
_EXCEPTION_LABELS = {
    "low_re_corners": "低 Re 死角热量占比（上限 5%）",
    "size_transfer": "尺寸迁移（决策 1a-A，仅芯体阻力，无实物验证）",
    "unknown_port_transfer": "未知/自定义端口迁移（决策 1a-A，无联箱压损与实物验证）",
    "water_geometry_transfer": "水侧单几何来源迁移（决策 1b 水侧）",
    "air_geometry_transfer": (
        "Gyroid 空气侧阻力标定几何迁移（ASSUMP-AIR-SF-GEOM-TRANSFER）"
        "。假定换热器与试件的 sF 比值不随胞元几何变化。仅有一种换热器胞元几何，迁移未经验证"
    ),
    "df_speed_admission": "准备窗内速度研究准入（决策 1c-A，该速度无实测数据）",
}

@dataclass(frozen=True)
class PeekDesignData:
    index: int; topo: str; l_mm: float; t_mm: float; V_m3: float; weight_kg: float
    dP_hot_max: float; dP_cold_max: float; Re_hot_max: float; Re_cold_max: float
    tags: Sequence[str] = (); validity_kind: str = "ok"; validity_text: str = "域内"

@dataclass(frozen=True)
class ObjectiveCell:
    label: str; value: str; tone: str = "fg"

@dataclass(frozen=True)
class SpecRow:
    label: str; value: str; status_kind: str | None = None; tone: str = "fg"

@dataclass(frozen=True)
class FrontListItem:
    index: int; primary_value: float; primary_text: str; secondary_text: str; secondary_tone: str = "sub"

@dataclass(frozen=True)
class ConditionCell:
    condition_id: str; mass_flow_a_kg_s: float | None = None; mass_flow_b_kg_s: float | None = None; detail_text: str = ""

@dataclass(frozen=True)
class SelectedQuickDesignData:
    title_html: str; tags: Sequence[str] = ()
    objectives: tuple[ObjectiveCell, ObjectiveCell] = (ObjectiveCell("芯体体积", "—"), ObjectiveCell("重量", "—"))
    spec_rows: Sequence[SpecRow] = (); case_rows: Sequence[tuple[str, str]] = ()

@dataclass(frozen=True)
class SelectedDesignData:
    index: int; objectives: tuple[ObjectiveCell, ObjectiveCell]
    spec_rows: Sequence[SpecRow] = (); front_items: Sequence[FrontListItem] = ()
    conditions: Sequence[ConditionCell] = (); tag: str = "Pareto 前沿"
    front_title: str = "前沿方案"; front_sort_label: str = "压降比 ↑"
    objective_mode: str = "mean"; imported_conditions: bool = False
    can_load: bool = True; can_export: bool = True

def format_objective_summary(n_conditions: int, objective_mode: str = "mean", *, imported: bool = False) -> str:
    if objective_mode in ("mass", "mass_requirements"):
        return "逐项达标"
    return "当前工况" if (not imported and n_conditions <= 1) else f"{n_conditions} 工况均值"

def _hidpi_pixmap(side_w: int, side_h: int, draw: Callable[[QPainter], None]) -> QPixmap:
    pm = QPixmap(side_w * 3, side_h * 3)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    draw(p)
    p.end()
    pm.setDevicePixelRatio(3)
    return pm

def _render_icon(name: str, color: str, size: int = 14, stroke: float = 1.65) -> QIcon:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round">{_ICON_PATHS[name]}</svg>'
    )
    return QIcon(_hidpi_pixmap(size, size, QSvgRenderer(QByteArray(svg.encode())).render))

def _enable_tnum(widget: QWidget) -> None:
    font = widget.font()
    font.setFeature(QFont.Tag("tnum"), 1)
    widget.setFont(font)

def _clear_layout(layout: QLayout) -> None:
    while layout.count():
        w = layout.takeAt(0).widget()
        if w is not None:
            w.hide(); w.setParent(None); w.deleteLater()

def _lay(layout_cls: type[QVBoxLayout] | type[QHBoxLayout], parent: QWidget | None = None,
         margins: tuple[int, int, int, int] = (0, 0, 0, 0), spacing: int = 0) -> Any:
    lay = layout_cls(parent) if parent is not None else layout_cls()
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return lay

def _box(layout_cls: type[QVBoxLayout] | type[QHBoxLayout], margins: tuple[int, int, int, int] = (0, 0, 0, 0), spacing: int = 0) -> tuple[QWidget, Any]:
    w = QWidget()
    w.setStyleSheet("background: transparent;")
    return w, _lay(layout_cls, w, margins, spacing)

class _ConditionName(QLabel):
    _flags = Qt.TextFlag.TextWrapAnywhere | Qt.AlignmentFlag.AlignLeading | Qt.AlignmentFlag.AlignVCenter
    def minimumSizeHint(self) -> QSize: return QSize(0, self.fontMetrics().height())
    def heightForWidth(self, width: int) -> int:
        return self.fontMetrics().boundingRect(0, 0, max(1, width), 0, self._flags, self.text()).height()
    def paintEvent(self, event) -> None:
        self.style().drawItemText(QPainter(self), self.contentsRect(), self._flags, self.palette(), self.isEnabled(), self.text(), self.foregroundRole())

class _WrapLabel(QLabel):
    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setWordWrap(True)
        self._line_hint: tuple[tuple[str, str], QSize] | None = None
    def sizeHint(self) -> QSize:
        key = (self.text(), self.font().key())
        if self._line_hint is None or self._line_hint[0] != key:
            lines = self.heightForWidth(_ONE_LINE_PROBE)
            lo, hi = max(1, self.minimumSizeHint().width()), _ONE_LINE_PROBE
            while lo < hi:
                mid = (lo + hi) // 2
                if self.heightForWidth(mid) <= lines:
                    hi = mid
                else:
                    lo = mid + 1
            self._line_hint = (key, QSize(lo, lines))
        return self._line_hint[1]

def _align_columns(columns: Sequence[Sequence[QWidget]], minimums: Sequence[int]) -> list[int]:
    widths = []
    for widgets, minimum in zip(columns, minimums, strict=True):
        for w in widgets: w.ensurePolished()
        width = max((minimum, *(w.sizeHint().width() for w in widgets)))
        for w in widgets: w.setMinimumWidth(width)
        widths.append(width)
    return widths

def _make_label(
    text: str, size_px: float, color_hex: str, weight: int = 400,
    align: Qt.AlignmentFlag | None = None, *, label_type: type[QLabel] = QLabel,
) -> QLabel:
    lab = label_type(text)
    if "<" in text: lab.setTextFormat(Qt.TextFormat.RichText)
    if align is not None: lab.setAlignment(align)
    lab.setStyleSheet(f"color: {color_hex}; font-size: {size_px}px; font-weight: {weight}; background: transparent;")
    _enable_tnum(lab)
    return lab

def _status_mark(kind: str, tokens: Mapping[str, Any], size: float = 6.5) -> QLabel:
    color, side = QColor(tokens[_STATUS_COLOR_KEY.get(kind, "tert")]), int(size) + 2
    def _draw(p: QPainter) -> None:
        p.scale(3, 3); p.setPen(Qt.PenStyle.NoPen); p.setBrush(color)
        if kind == "warn":
            p.drawPolygon(QPolygonF([QPointF(side / 2, 1.0), QPointF(side - 1.0, side - 1.4), QPointF(1.0, side - 1.4)]))
        else:
            p.drawEllipse(QPointF(side / 2, side / 2), size / 2, size / 2)
    lab = QLabel()
    lab.setPixmap(_hidpi_pixmap(side, side, _draw))
    lab.setFixedSize(side, side)
    lab.setStyleSheet("background: transparent;")
    return lab

class _Hairline(QWidget):
    def __init__(self, color_hex: str, *, vertical: bool = False, length: int | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color, self._vertical = QColor(color_hex), vertical
        if vertical:
            if length is not None:
                self.setFixedSize(1, length)
            else:
                self.setFixedWidth(1)
                self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        else:
            self.setFixedHeight(1)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setPen(QPen(self._color, 0.5))
        p.drawLine(QPointF(0.25, 0.0), QPointF(0.25, float(self.height()))) if self._vertical else p.drawLine(QPointF(0.0, 0.25), QPointF(float(self.width()), 0.25))
        p.end()

def _inset_hairline(color_hex: str, left: int = 16, right: int = 0) -> QWidget:
    wrap, lay = _box(QHBoxLayout, (left, 0, right, 0))
    lay.addWidget(_Hairline(color_hex))
    return wrap

class _CrispFrame(QFrame):
    def __init__(self, *, radius: float, bg_hex: str, border_hex: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._radius, self._bg, self._border = radius, QColor(bg_hex), QColor(border_hex)
        self.setStyleSheet("background: transparent; border: none;")
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(self._bg)
        p.setPen(QPen(self._border, 0.5))
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0), self._radius, self._radius)
        p.end()

def _tag_chip(text: str, tokens: Mapping[str, Any], *, accent: bool = False) -> QFrame:
    chip = _CrispFrame(radius=5.0, bg_hex=tokens["accent_soft" if accent else "sunken"], border_hex=tokens["border"])
    chip.setFixedHeight(20)
    chip.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    _lay(QHBoxLayout, chip, (6, 1, 6, 1)).addWidget(_make_label(text, 10.5, tokens["accent_fg" if accent else "sub"], weight=600 if accent else 500))
    return chip

def _add_spec_rows(panel_layout: QVBoxLayout, rows: Sequence[SpecRow], field_w: int, t: Mapping[str, Any]) -> None:
    spec_block, sv = _box(QVBoxLayout)
    holders, wrapped = [], []
    for idx, row in enumerate(rows):
        if idx: sv.addWidget(_inset_hairline(t["border"], left=16))
        wrap = row.status_kind is not None
        rw, rl = _box(QHBoxLayout, (16, 5, 16, 5), 8)
        rw.setMinimumHeight(28)
        rl.addWidget(_make_label(row.label, 12.5, t["sub"], label_type=_WrapLabel), 1)
        holder, hl = _box(QHBoxLayout, (8, 0, 0, 0), 6)
        val_color = t.get(row.tone, t["fg"])
        if wrap:
            hl.addWidget(_status_mark(row.status_kind, t, size=6.5))
            value = _make_label(row.value, 12.5, val_color, weight=500, label_type=_WrapLabel)
            value.setTextFormat(Qt.TextFormat.PlainText)
            hl.addWidget(value, 1)
        else:
            hl.addWidget(_make_label(row.value, 12.5, val_color))
            hl.addStretch(1)
        rl.addWidget(holder)
        (wrapped if wrap else holders).append(holder)
        sv.addWidget(rw)
    panel_layout.addWidget(spec_block)
    width, = _align_columns((holders,), (field_w,))
    for holder in wrapped: holder.setFixedWidth(width)

def _add_objectives_bar(panel_layout: QVBoxLayout, objectives: Sequence[ObjectiveCell], t: Mapping[str, Any]) -> None:
    obj_bar, ol = _box(QHBoxLayout)
    obj_bar.setFixedHeight(52)
    for pos, cell in enumerate(objectives):
        if pos: ol.addWidget(_Hairline(t["border"], vertical=True))
        col, cl = _box(QVBoxLayout, (16, 6, 12, 6), 1)
        cl.addWidget(_make_label(cell.label, 11.0, t["sub"]))
        cl.addWidget(_make_label(cell.value, 15.0, t.get(cell.tone, t["fg"]), weight=600))
        ol.addWidget(col, 1)
    panel_layout.addWidget(obj_bar)
    panel_layout.addWidget(_Hairline(t["border"]))

def _band_header(
    title: str, tokens: Mapping[str, Any], *, first: bool = False, count: int | None = None,
    tag: str | None = None, right_text: str | None = None,
    actions: Sequence[tuple[str, str, bool, Callable[[], None]]] = (),
) -> QWidget:
    wrap, vl = _box(QVBoxLayout)
    if not first: vl.addWidget(_Hairline(tokens["border"]))
    bar = QFrame()
    bar.setObjectName("designBandBar")
    bar.setMinimumHeight(31)
    bar.setStyleSheet(f"QFrame#designBandBar {{ background: {tokens['sunken']}; border: none; }}")
    hl = _lay(QHBoxLayout, bar, (16, 4, 12, 4), 6)
    hl.addWidget(_make_label(title, 11.5, tokens["sub"], weight=600, label_type=_WrapLabel))
    if count is not None: hl.addWidget(_make_label(str(count), 11.5, tokens["tert"], weight=500))
    if tag: hl.addWidget(_tag_chip(tag, tokens, accent=True))
    hl.addStretch(1)
    if right_text: hl.addWidget(_make_label(right_text, 11.0, tokens["tert"], weight=500))
    for text, icon_name, enabled, callback in actions:
        btn = QPushButton(text)
        btn.setFixedHeight(20); btn.setEnabled(enabled)
        btn.setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor)
        icon_color = tokens["accent_fg" if enabled else "tert"]
        btn.setIcon(_render_icon(icon_name, icon_color, size=13, stroke=1.75))
        btn.setIconSize(QSize(13, 13))
        btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {icon_color}; padding: 0 2px 0 4px; "
            f"font-size: 12px; font-weight: 500; border-radius: 5px; }} QPushButton:hover {{ background: {tokens['hover']}; }}"
        )
        btn.clicked.connect(callback)
        hl.addWidget(btn)
    vl.addWidget(bar); vl.addWidget(_Hairline(tokens["border"]))
    return wrap

class MinimalDotTrack(QWidget):
    def __init__(self, fraction: float, *, active: bool = False, width: int = 60, tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = {**get_theme(), **(tokens or {})}
        self._fraction, self._active, self._width = max(0.0, min(1.0, float(fraction))), active, width
        self.setFixedHeight(16); self.setMinimumWidth(min(width, _TRACK_MIN_WIDTH))
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    def sizeHint(self) -> QSize: return QSize(self._width, 16)
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens); self.update()
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, cy = float(self.width()), float(self.height()) / 2.0
        p.setPen(QPen(QColor(self._tokens["border_strong"]), 0.75))
        p.drawLine(QPointF(4.0, cy), QPointF(w - 4.0, cy))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(self._tokens["accent" if self._active else "tert"]))
        r = 3.0 if self._active else 2.1
        p.drawEllipse(QPointF(4.0 + self._fraction * (w - 8.0), cy), r, r)
        p.end()

class _FrontRow(QFrame):
    clicked = Signal(int)
    def __init__(self, item: FrontListItem, *, fraction: float, selected: bool, track_width: int, tokens: Mapping[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._index, self._selected, self._tokens = item.index, selected, tokens
        self.setObjectName("frontRowSel" if selected else "frontRow")
        self.setFixedHeight(26); self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            f"QFrame#frontRowSel {{ background: {tokens['accent_soft']}; border: none; border-radius: 7px; }}"
            if selected else
            f"QFrame#frontRow {{ background: transparent; border: none; border-radius: 7px; }} QFrame#frontRow:hover {{ background: {tokens['row_hover']}; }}"
        )
        lay = _lay(QHBoxLayout, self, (6, 0, 6, 0), 6)
        w, right = (600 if selected else 400), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        id_lab = _make_label(f"#{item.index}", 12.5, tokens["accent_fg" if selected else "fg"], weight=w)
        primary_lab = _make_label(item.primary_text, 12.5, tokens["fg"], weight=w, align=right)
        secondary_lab = _make_label(item.secondary_text, 12.5, tokens.get(item.secondary_tone, tokens["sub"]), weight=w, align=right)
        lay.addWidget(id_lab); lay.addWidget(MinimalDotTrack(fraction, active=selected, width=track_width, tokens=tokens))
        lay.addStretch(1); lay.addWidget(primary_lab); lay.addWidget(secondary_lab)
        self.columns = (id_lab, primary_lab, secondary_lab)
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._index); event.accept(); return
        super().mousePressEvent(event)

class DesignPeekCard(QWidget):
    details_requested = Signal(int)
    def __init__(self, data: PeekDesignData | None = None, *, shadow: bool = True, tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = {**get_theme(), **(tokens or {})}
        self._data, self._shadow = data, shadow
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        pad = 14 if shadow else 0
        self._outer = _lay(QVBoxLayout, self, (pad, pad, pad, pad))
        self._rebuild()
    def set_design(self, data: PeekDesignData | None) -> None:
        self._data = data; self.setVisible(data is not None); self._rebuild()
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens); self._rebuild()
    def _rebuild(self) -> None:
        _clear_layout(self._outer)
        d = self._data
        if d is None:
            return
        t = self._tokens
        card = _CrispFrame(radius=10.0, bg_hex=t["popover"], border_hex=t["border"])
        lay = _lay(QHBoxLayout, card, (16, 10, 12, 10), 16)
        title_col = _lay(QVBoxLayout, spacing=4)
        title_col.addWidget(_make_label(f"{d.topo} · {SYM['L']} {val_unit(f'{d.l_mm:g}', 'mm')} · {SYM['t']} {val_unit(f'{d.t_mm:g}', 'mm')}", 13.0, t["fg"], weight=600))
        if d.tags:
            tags_row = _lay(QHBoxLayout, spacing=5)
            for tag in d.tags: tags_row.addWidget(_tag_chip(_TAG_LABELS.get(tag, tag), t, accent=False))
            tags_row.addStretch(1); title_col.addLayout(tags_row)
        lay.addLayout(title_col); lay.addWidget(_Hairline(t["border"], vertical=True, length=34))
        for name, val in (
            (f"体积 {SYM['V']}", val_unit(f"{d.V_m3 * 1e3:.3f}", "L")), ("重量", val_unit(f"{d.weight_kg:.3f}", "kg")),
            (f"热 / 冷压损 {SYM['dP_rel']}", val_unit(f"{d.dP_hot_max * 100:.2f} / {d.dP_cold_max * 100:.2f}", "%")),
            (f"{SYM['Re']} 热 / 冷", f"{d.Re_hot_max:.0f} / {d.Re_cold_max:.0f}"),
        ):
            col = _lay(QVBoxLayout, spacing=2)
            col.addWidget(_make_label(name, 11.0, t["tert"])); col.addWidget(_make_label(val, 13.0, t["fg"], weight=500))
            lay.addLayout(col)
        lay.addWidget(_Hairline(t["border"], vertical=True, length=34))
        validity_row = _lay(QHBoxLayout, spacing=6)
        validity_row.addWidget(_status_mark(d.validity_kind, t, size=6.5))
        validity_row.addWidget(_make_label(d.validity_text, 12.0, t["fg"], weight=500))
        lay.addLayout(validity_row)
        detail_btn = QPushButton("详情")
        detail_btn.setFixedHeight(26); detail_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        detail_btn.setIcon(_render_icon("chevr", t["sub"], size=14, stroke=1.65)); detail_btn.setIconSize(QSize(14, 14))
        detail_btn.setStyleSheet(
            f"QPushButton {{ background: {t['panel']}; border: 1px solid {t['border_strong']}; border-radius: 6px; padding: 0 10px; font-size: 12px; color: {t['fg']}; }} "
            f"QPushButton:hover {{ background: {t['hover']}; }}"
        )
        detail_btn.clicked.connect(lambda _=False, idx=d.index: self.details_requested.emit(idx))
        lay.addWidget(detail_btn)
        if self._shadow:
            for target, blur, oy, key in ((card, 7, 2, "shadow_key"), (self, 24, 5, "shadow_ambient")):
                fx = QGraphicsDropShadowEffect(target)
                fx.setBlurRadius(blur); fx.setOffset(0, oy); fx.setColor(QColor(*t[key]))
                target.setGraphicsEffect(fx)
        self._outer.addWidget(card); self.adjustSize()

class _SelectedPanelBase(QWidget):
    _empty_text: str = ""
    def __init__(self, data: Any = None, *, compact: bool = False, tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = {**get_theme(), **(tokens or {})}
        self._compact, self._data = compact, data
        self.setStyleSheet("background: transparent;")
        self._layout = _lay(QVBoxLayout, self)
        self._rebuild()
    def set_data(self, data: Any) -> None: self._data = data; self._rebuild()
    def set_compact(self, compact: bool) -> None:
        if self._compact != compact: self._compact = compact; self._rebuild()
    def apply_theme(self, tokens: Mapping[str, Any]) -> None: self._tokens.update(tokens); self._rebuild()
    def _show_empty(self) -> None:
        empty, el = _box(QVBoxLayout, (16, 28, 16, 28))
        el.addWidget(_make_label(self._empty_text, 12.5, self._tokens["sub"], align=Qt.AlignmentFlag.AlignCenter))
        self._layout.addWidget(empty)
    def _rebuild(self) -> None: raise NotImplementedError

class SelectedDesignPanel(_SelectedPanelBase):
    _empty_text = "尚未选择方案"
    load_requested = Signal(int)
    export_requested = Signal(int)
    front_item_selected = Signal(int)

    def _rebuild(self) -> None:
        _clear_layout(self._layout)
        d, t = self._data, self._tokens
        if d is None:
            self._show_empty(); return
        self._layout.addWidget(_band_header(
            f"方案 #{d.index}", t, first=True, tag=d.tag or None,
            actions=(
                ("载入", "upload", d.can_load, lambda _=False, idx=d.index: self.load_requested.emit(idx)),
                ("导出坐标", "download", d.can_export, lambda _=False, idx=d.index: self.export_requested.emit(idx)),
            ),
        ))
        _add_objectives_bar(self._layout, d.objectives, t)
        if d.spec_rows:
            _add_spec_rows(self._layout, d.spec_rows, _FIELD_WIDTH_COMPACT if self._compact else _FIELD_WIDTH_DESKTOP, t)
        if d.front_items:
            self._layout.addWidget(_band_header(d.front_title, t, count=len(d.front_items), right_text=d.front_sort_label))
            values = [item.primary_value for item in d.front_items]
            v_lo, v_hi = min(values), max(values)
            span, track_w = max(1e-9, v_hi - v_lo), (42 if self._compact else 60)
            fwrap, fl = _box(QVBoxLayout, (8, 6, 8, 8))
            items, rows = list(d.front_items), []
            for pos, item in enumerate(items):
                selected = item.index == d.index
                frac = 0.5 if v_hi == v_lo else (item.primary_value - v_lo) / span
                rw = _FrontRow(item, fraction=frac, selected=selected, track_width=track_w, tokens=t)
                rw.clicked.connect(self.front_item_selected.emit)
                rows.append(rw); fl.addWidget(rw)
                if pos < len(items) - 1 and not selected and items[pos + 1].index != d.index:
                    fl.addWidget(_inset_hairline(t["border"], left=8, right=8))
            self._layout.addWidget(fwrap)
            _align_columns(tuple(zip(*(row.columns for row in rows))), _FRONT_COLUMN_WIDTHS)
        if d.conditions:
            n_cond = len(d.conditions)
            obj_text = format_objective_summary(n_cond, d.objective_mode, imported=d.imported_conditions)
            self._layout.addWidget(_band_header("工况", t, count=n_cond, right_text=f"目标：{obj_text}"))
            cwrap, cw = _box(QVBoxLayout, (16, 8, 16, 12))
            cgrid = _CrispFrame(radius=8.0, bg_hex=t["canvas"], border_hex=t["border"])
            cgv = _lay(QVBoxLayout, cgrid, (1, 1, 1, 1))
            gh = QFrame()
            gh.setStyleSheet(f"background: {t['sunken']}; border: none; border-top-left-radius: 7px; border-top-right-radius: 7px;")
            gh.setMinimumHeight(25)
            ghl = _lay(QHBoxLayout, gh, (10, 0, 10, 0))
            flow_label = _make_label(f"质量流量 {SYM['m_A']} / {SYM['m_B']} [kg/s]", 11.0, t["sub"], weight=500)
            flow_label.setWordWrap(True); ghl.addWidget(flow_label, 1)
            share_text = "逐项约束" if d.objective_mode in ("mass", "mass_requirements") else (f"各占 1/{n_cond}" if n_cond > 1 else "")
            if share_text: ghl.addWidget(_make_label(share_text, 11.0, t["tert"], weight=500))
            cgv.addWidget(gh)
            conds = list(d.conditions)
            cols = 1 if n_cond == 1 or any(c.detail_text for c in conds) else 2
            for start in range(0, n_cond, cols):
                cgv.addWidget(_Hairline(t["border"]))
                rw, rl = _box(QHBoxLayout); rw.setMinimumHeight(42)
                for col_i in range(cols):
                    if col_i: rl.addWidget(_Hairline(t["border"], vertical=True))
                    idx = start + col_i
                    cell, cl = _box(QVBoxLayout, (10, 4, 10, 4), 1)
                    if idx < n_cond:
                        c = conds[idx]
                        name = _make_label(c.condition_id, 12.0, t["fg"], weight=600, label_type=_ConditionName)
                        name.setTextFormat(Qt.TextFormat.PlainText); name.setWordWrap(True)
                        name.setToolTip(c.condition_id); name.setAccessibleName(c.condition_id)
                        cl.addWidget(name)
                        detail = c.detail_text or (
                            f"A {'—' if c.mass_flow_a_kg_s is None else f'{c.mass_flow_a_kg_s:.4f}'} · "
                            f"B {'—' if c.mass_flow_b_kg_s is None else f'{c.mass_flow_b_kg_s:.4f}'}"
                        )
                        dl = _make_label(detail, 11.0, t["tert"])
                        dl.setTextFormat(Qt.TextFormat.PlainText); dl.setWordWrap(True)
                        cl.addWidget(dl)
                    rl.addWidget(cell, 1)
                cgv.addWidget(rw)
            cw.addWidget(cgrid); self._layout.addWidget(cwrap)

class QuickVerificationPanel(QWidget):
    options_changed = Signal()
    def __init__(self, parent=None):
        super().__init__(parent)
        from tm1.applications.design.verify_3d import DEFAULT_TOP_K
        self.entry = self.verification = None
        layout = _lay(QVBoxLayout, self, (12, 8, 12, 8), 6)
        self.title = QLabel("三维复核"); self.title.setWordWrap(True); self.title.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.title)
        form = QFormLayout()
        self.count = QSpinBox(); self.count.setRange(1, DEFAULT_TOP_K); self.count.setValue(DEFAULT_TOP_K)
        self.ports = QComboBox(); self.ports.addItem("全开口", "full_open"); self.ports.addItem("上海错列", "shanghai_staggered")
        self._df_mode = "cfd_smooth"
        self.drag = QLabel("CFD 光滑壁面"); self.drag.setWordWrap(True)
        self.drag.setToolTip("三维复核沿用本次初筛的实际阻力口径；如需更改，请在“输入”页修改阻力模型并重新初筛。")
        for cap, w in (("按体积取前几项", self.count), ("端口", self.ports), ("阻力模型", self.drag)): form.addRow(cap, w)
        layout.addLayout(form)
        self.fine = QCheckBox("细网终验"); self.fine.setChecked(True)
        self.verify = QPushButton("一键 3D 复核")
        actions = QHBoxLayout(); actions.addWidget(self.fine); actions.addWidget(self.verify, 1)
        layout.addLayout(actions)
        for sig in (self.count.valueChanged, self.ports.currentIndexChanged, self.fine.toggled):
            sig.connect(lambda _v: self.options_changed.emit())
        def _wrap_lbl(*, plain: bool = False) -> QLabel:
            lbl = QLabel(); lbl.setWordWrap(True)
            if plain: lbl.setTextFormat(Qt.TextFormat.PlainText)
            return lbl
        self.label, self.details = _wrap_lbl(), _wrap_lbl(plain=True)
        self.condition = QComboBox(); self.condition.currentIndexChanged.connect(self._show_condition)
        self.comparison = QWidget()
        table = QGridLayout(self.comparison); table.setContentsMargins(0, 0, 0, 0); table.setHorizontalSpacing(4)
        for col, caption in enumerate(("指标", "快算", "3D 粗网", "3D 细网", "余量 %")):
            table.addWidget(QLabel(caption), 0, col)
        self.cells = []
        for row, metric in enumerate(("热 Q [kW]", "热压损 [%]", "冷压损 [%]", "热出口 [K]", "冷出口 [K]"), 1):
            table.addWidget(QLabel(metric), row, 0)
            values = [QLabel() for _ in range(4)]
            for col, val in enumerate(values, 1):
                val.setAlignment(Qt.AlignmentFlag.AlignRight); table.addWidget(val, row, col)
            self.cells.append(values)
        self.comparison.setToolTip("余量为细网相对约束余量，正数表示有余量。")
        self.condition_detail, self.load, self.accuracy = _wrap_lbl(plain=True), QPushButton("载入到三维算例"), _wrap_lbl()
        for w in (self.label, self.details, self.condition, self.comparison, self.condition_detail, self.load, self.accuracy):
            layout.addWidget(w)
        self.set_result(None, None)
    def set_screening_drag_mode(self, df_mode: str, *, note: str = "") -> None:
        self._df_mode = "experimental" if df_mode == "experimental" else "cfd_smooth"
        label = "实验标定" if self._df_mode == "experimental" else "CFD 光滑壁面"
        self.drag.setText(f"{label}（{note}）" if note else label)
    def options(self):
        return dict(top_k=self.count.value(), port_template=self.ports.currentData(), df_mode=self._df_mode, fine_check=self.fine.isChecked(), allow_low_re_corners=True)
    def set_result(self, verification, entry):
        self.verification, self.entry = verification, entry
        self.condition.blockSignals(True); self.condition.clear()
        self.label.setText("" if self.fine.isChecked() else "待核")
        self.details.clear(); self.accuracy.clear()
        if verification:
            notes = verification["accuracy_statement"]
            self.accuracy.setText("\n".join(notes[k]["note_zh"] for k in ("air_side", "water_side", "core_and_transfer_scope")))
            track, recommended = verification["recommendation_track"], verification["recommended"]
            is_winner = bool(entry and recommended and entry["rank_3d"] == recommended["rank_3d"])
            detail: list[str] = []
            if entry is None: caption = "未进入本次复核范围"
            elif not verification["policy"]["fine_check"]: caption = "待核"
            elif is_winner:
                caption = verification["recommendation_label_zh"]
                if track == "exploration":
                    used = recommended["exceptions_used"]
                    detail.append("采用的研究例外：" + "、".join(_EXCEPTION_LABELS.get(k, k) for k in used))
                    if "low_re_corners" in used:
                        shares = recommended["low_re_heat_share_max"]
                        detail.append("各工况最大低 Re 热量占比：" + "，".join(
                            f"{name} {'无数据' if shares[s] is None else f'{shares[s]:.2%}'}" for s, name in (("A", "热侧 A"), ("B", "冷侧 B"))
                        ))
            elif entry["fine_check_status"] == "flipped": caption = "细网终验未通过"
            elif not entry["coarse_summary"]["constraints_passed"]: caption = "粗网约束未通过"
            elif entry["coarse_summary"]["unapproved_rejects"]: caption = "未通过复核资格"
            else: caption = "未获终验推荐"
            if entry:
                detail.extend(entry["fine_flip_reasons"]); detail.extend(entry["coarse_summary"]["unapproved_rejects"])
                for cond in entry["coarse_conditions"]: self.condition.addItem(f"工况 {cond['case']}", cond["case"])
            self.label.setText(caption)
            theme, expl = get_theme(), (is_winner and track == "exploration")
            self.label.setStyleSheet(f"color: {theme['warn' if expl else 'fg']}; font-weight: {800 if expl else 600};")
            self.details.setText("\n".join(dict.fromkeys(detail)))
        else:
            self.label.setStyleSheet("")
        self.details.setVisible(bool(self.details.text())); self.condition.blockSignals(False)
        for w, vis in ((self.condition, entry is not None), (self.comparison, entry is not None), (self.accuracy, bool(verification)), (self.load, entry is not None)):
            w.setVisible(vis)
        self._show_condition()
    def condition_rows(self):
        if self.entry is None: return {}, {}, {}
        case = self.condition.currentData()
        match = lambda rows: next((row for row in rows if row["case"] == case), {})
        return match(self.entry["approx"]["percase"]), match(self.entry["coarse_conditions"]), match(self.entry["fine_conditions"])
    def _show_condition(self):
        approx, coarse, fine = self.condition_rows()
        selected = fine or coarse
        reasons = [selected.get("reason"), *((selected.get("constraints") or {}).get("violations") or ())]
        self.condition_detail.setText("\n".join(r for r in reasons if r))
        self.condition_detail.setVisible(bool(self.condition_detail.text()))
        self.load.setEnabled(bool(selected.get("artifacts")))
        self.load.setToolTip("载入所选工况的" + ("细网" if fine else "粗网") + "输入与场图")
        constraints, thermal = fine.get("constraints") or {}, (fine.get("constraints") or {}).get("thermal") or {}
        metrics = (
            ("Q_W", "Q_hot_W", 0.001, thermal if thermal.get("kind") == "duty" else {}),
            ("dP_hot_frac", "dP_hot_frac", 100, constraints.get("dP_hot") or {}),
            ("dP_cold_frac", "dP_cold_frac", 100, constraints.get("dP_cold") or {}),
            ("T_out_hot_K", "T_out_hot_K", 1, thermal if thermal.get("kind") == "outlet_temperature" else {}),
            ("T_out_cold_K", "T_out_cold_K", 1, {}),
        )
        for cells, (quick_key, key, scale, margin) in zip(self.cells, metrics):
            values = (approx.get(quick_key), (coarse.get("metrics") or {}).get(key), (fine.get("metrics") or {}).get(key))
            precision = ".2f" if key in ("T_out_hot_K", "T_out_cold_K") else ".3g"
            for cell, val in zip(cells[:3], values):
                cell.setText(format(val * scale, precision) if isinstance(val, (float, int)) else "—")
            margin_norm = margin.get("margin_norm")
            cells[3].setText(f"{100 * margin_norm:.3g}" if isinstance(margin_norm, (float, int)) else "—")

class SelectedQuickDesignPanel(_SelectedPanelBase):
    _empty_text = "尚未选择可行设计"
    def _rebuild(self) -> None:
        _clear_layout(self._layout)
        d, t = self._data, self._tokens
        if d is None: self._show_empty(); return
        first_tag = _TAG_LABELS.get(d.tags[0], d.tags[0]) if d.tags else None
        self._layout.addWidget(_band_header(d.title_html, t, first=True, tag=first_tag))
        _add_objectives_bar(self._layout, d.objectives, t)
        if d.spec_rows:
            _add_spec_rows(self._layout, d.spec_rows, _FIELD_WIDTH_COMPACT if self._compact else _FIELD_WIDTH_DESKTOP, t)
        if d.case_rows:
            self._layout.addWidget(_band_header("逐工况记录", t, count=len(d.case_rows)))
            cblock, cv = _box(QVBoxLayout, (0, 0, 0, 8))
            for idx, (cid, summary) in enumerate(d.case_rows):
                if idx: cv.addWidget(_inset_hairline(t["border"], left=16))
                rw, rl = _box(QVBoxLayout, (16, 6, 16, 6), 2)
                rl.addWidget(_make_label(cid, 12.0, t["fg"], weight=600))
                rl.addWidget(_make_label(summary, 11.0, t["sub"]))
                cv.addWidget(rw)
            self._layout.addWidget(cblock)

__all__ = [
    "ConditionCell", "DesignPeekCard", "FrontListItem", "MinimalDotTrack",
    "ObjectiveCell", "PeekDesignData", "SelectedDesignData", "SelectedDesignPanel",
    "SelectedQuickDesignData", "SelectedQuickDesignPanel", "SpecRow", "format_objective_summary",
]
