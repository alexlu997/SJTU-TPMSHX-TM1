from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import ceil, isfinite
from pathlib import Path
import sys
from typing import Any

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPolygonF, QTextDocument
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QHeaderView, QPushButton, QSizePolicy,
    QStyle, QStyledItemDelegate, QVBoxLayout, QWidget,
)

from tm1.applications.gui.ui.widgets.design_peek import DesignPeekCard
from tm1.applications.gui.ui.theme.symbols import SYM, TIMES
from tm1.applications.gui.ui.theme.theme import RADIUS_BTN, RADIUS_INPUT, get_theme
from tm1.applications.gui.ui.vis3d.dp_view import VolumeDpView


_FIELD_WIDTH_DESKTOP = 168
_FIELD_WIDTH_COMPACT = 150
_ENERGY_COLUMNS = [
    "构型", "算例", "热侧 Q [W]", "冷侧 Q [W]", "能量不平衡 [%]",
    "诊断状态", "诊断原因", "数值收敛", "构型可行", "终验原因",
]
_ENERGY_STATUS_LABELS = {"available": "可用", "insufficient_data": "数据不足", "unavailable": "不可用"}
_QD_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("拓扑", "拓扑", "l"), (f"{SYM['L']} [mm]", "L [mm]", "r"), (f"{SYM['t']} [mm]", "t [mm]", "r"),
    (f"{SYM['W_H']} [mm]", f"W {TIMES} H [mm]", "r"), (f"{SYM['L_x']} [mm]", "Lx [mm]", "r"),
    ("体积 [L]", "体积 [L]", "r"), ("重量 [kg]", "重量 [kg]", "r"),
    ("热侧压损 [%]", "热侧压损 [%]", "r"), ("冷侧压损 [%]", "冷侧压损 [%]", "r"),
    (f"{SYM['Re']} 热", "Re 热", "r"), (f"{SYM['Re']} 冷", "Re 冷", "r"),
    ("验证域", "验证域", "l"), ("标签", "标签", "l"),
)
_TAG_LABELS = {"min-V": "最小体积", "min-wt": "最轻", "min-dP": "最小压损"}

def _flist(text: str) -> list[float]:
    values = [float(v) for v in text.replace("|", ",").split(",") if v.strip()]
    for v in values:
        if not isfinite(v):
            raise ValueError(f"候选尺寸须为有限数: {v}")
    return values

def _enable_tnum(widget: QWidget) -> None:
    font = widget.font()
    font.setFeature(QFont.Tag("tnum"), 1)
    widget.setFont(font)

def _fmt_num(value: Any, fmt: str) -> str:
    if value is None or isinstance(value, bool):
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    return format(num, fmt) if isfinite(num) else "—"

def _format_tag_chip(raw_tag: str) -> str:
    prefix = "已完成候选内 "
    return prefix + _TAG_LABELS.get(raw_tag[len(prefix):], raw_tag[len(prefix):]) if raw_tag.startswith(prefix) else _TAG_LABELS.get(raw_tag, raw_tag)

def _seg_btn_qss(t: Mapping[str, Any], pad_x: int) -> tuple[str, str]:
    on = f"QPushButton {{ background: {t['seg_on']}; color: {t['fg']}; border: 1px solid {t['border']}; border-radius: 5px; padding: 0 {pad_x}px; font-size: 12px; font-weight: 600; }}"
    off = f"QPushButton {{ background: transparent; color: {t['sub']}; border: none; border-radius: 5px; padding: 0 {pad_x}px; font-size: 12px; font-weight: 400; }} QPushButton:hover {{ color: {t['fg']}; }}"
    return on, off

def _checkbox_qss(t: Mapping[str, Any], *, fg: str | None = None, spacing: int = 0) -> str:
    extra = f"color: {fg}; font-size: 12.5px; " if fg else ""
    return (
        f"QCheckBox {{ {extra}spacing: {spacing}px; background: transparent; }}"
        f"QCheckBox::indicator {{ width: 15px; height: 15px; border-radius: 4px; border: 1px solid {t['chk_border']}; background: {t['chk_bg']}; }}"
        f"QCheckBox::indicator:checked {{ background: {t['chk_checked_bg']}; border: 1px solid {t['chk_checked_border']}; }}"
    )

def _box(layout_cls: type[QVBoxLayout] | type[QHBoxLayout], margins: tuple[int, int, int, int] = (0, 0, 0, 0), spacing: int = 0, parent: QWidget | None = None) -> tuple[QWidget, Any]:
    w = QWidget(parent)
    w.setStyleSheet("background: transparent;")
    lay = layout_cls(w)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return w, lay

def _add_seg_buttons(lay: QHBoxLayout, labels: Sequence[str], height: int, on_click, stretch: int = 0) -> list[QPushButton]:
    buttons: list[QPushButton] = []
    for idx, text in enumerate(labels):
        btn = QPushButton(text)
        btn.setFixedHeight(height)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda _c=False, i=idx: on_click(i))
        buttons.append(btn)
        lay.addWidget(btn, stretch)
    return buttons

class RichHeaderView(QHeaderView):
    def __init__(self, cols: tuple[tuple[str, str, str], ...], parent: QWidget | None = None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._cols = cols
        self.setHighlightSections(False)
        self.setDefaultAlignment(Qt.AlignmentFlag.AlignVCenter)
    def _make_doc(self, html: str, align_ch: str) -> QTextDocument:
        theme = get_theme()
        doc = QTextDocument()
        doc.setDocumentMargin(0)
        font = QFont(self.font())
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.DemiBold)
        doc.setDefaultFont(font)
        opt = doc.defaultTextOption()
        opt.setAlignment(Qt.AlignmentFlag.AlignRight if align_ch == "r" else Qt.AlignmentFlag.AlignLeft)
        doc.setDefaultTextOption(opt)
        align = "right" if align_ch == "r" else "left"
        doc.setHtml(f'<div align="{align}" style="color:{theme["sub"]}; font-size:11.5px; font-weight:600; white-space:nowrap;">{html}</div>')
        return doc
    def rich_width_hint(self, idx: int) -> int:
        html, _, align_ch = self._cols[idx]
        return int(ceil(self._make_doc(html, align_ch).idealWidth())) + 18
    def paintSection(self, painter: QPainter, rect: QRect, logicalIndex: int) -> None:
        theme = get_theme()
        painter.save()
        painter.fillRect(rect, QColor(theme["sunken"]))
        painter.setPen(QPen(QColor(theme["border"]), 0.5))
        y = float(rect.bottom()) - 0.25
        painter.drawLine(QPointF(float(rect.left()), y), QPointF(float(rect.right()), y))
        if 0 <= logicalIndex < len(self._cols):
            html, _, align_ch = self._cols[logicalIndex]
            doc = self._make_doc(html, align_ch)
            doc.setTextWidth(max(12.0, float(rect.width() - 16)))
            painter.translate(rect.left() + 8, rect.top() + (rect.height() - doc.size().height()) / 2.0)
            doc.drawContents(painter)
        painter.restore()

class _QdTableDelegate(QStyledItemDelegate):
    def paint(self, painter: QPainter, option, index) -> None:
        theme = get_theme()
        selected, col, rect = bool(option.state & QStyle.StateFlag.State_Selected), index.column(), option.rect
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(rect, QColor(theme["accent_soft" if selected else "canvas"]))
        painter.setPen(QPen(QColor(theme["border"]), 0.5))
        y = float(rect.bottom()) - 0.25
        painter.drawLine(QPointF(float(rect.left()), y), QPointF(float(rect.right()), y))
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        if col == 11:
            is_ok = text == "域内"
            x, cy = float(rect.left() + 8), float(rect.center().y()) + 0.5
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme["ok" if is_ok else "warn"]))
            if is_ok:
                painter.drawEllipse(QPointF(x + 3.25, cy), 3.1, 3.1)
            else:
                painter.drawPolygon(QPolygonF([QPointF(x + 3.5, cy - 3.2), QPointF(x + 6.8, cy + 2.8), QPointF(x + 0.2, cy + 2.8)]))
            font = QFont(option.font)
            font.setWeight(QFont.Weight.Medium)
            painter.setFont(font)
            painter.setPen(QColor(theme["fg" if is_ok else "warn"]))
            painter.drawText(QRect(rect.left() + 20, rect.top(), max(0, rect.width() - 26), rect.height()), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text)
        elif col == 12:
            x = float(rect.left() + 8)
            font = QFont(option.font)
            font.setPixelSize(11)
            font.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Medium)
            painter.setFont(font)
            fm = QFontMetrics(font)
            cy_top = rect.top() + (rect.height() - 20.0) / 2.0
            bg, fg = theme["accent_soft" if selected else "sunken"], theme["accent_fg" if selected else "sub"]
            for raw_tag in (part.strip() for part in text.split(",") if part.strip()):
                label = _format_tag_chip(raw_tag)
                chip_w = float(fm.horizontalAdvance(label) + 12)
                if x + chip_w > rect.right() - 4:
                    break
                chip_rect = QRectF(x, cy_top, chip_w, 20.0)
                painter.setBrush(QColor(bg))
                painter.setPen(QPen(QColor(theme["border"]), 0.5))
                painter.drawRoundedRect(chip_rect, 5.0, 5.0)
                painter.setPen(QColor(fg))
                painter.drawText(chip_rect, int(Qt.AlignmentFlag.AlignCenter), label)
                x += chip_w + 5.0
        else:
            align = Qt.AlignmentFlag.AlignRight if _QD_COLUMNS[col][2] == "r" else Qt.AlignmentFlag.AlignLeft
            font = QFont(option.font)
            font.setFeature(QFont.Tag("tnum"), 1)
            if selected and col == 0:
                font.setWeight(QFont.Weight.Medium)
            painter.setFont(font)
            fg_brush = index.data(Qt.ItemDataRole.ForegroundRole)
            painter.setPen(fg_brush.color() if fg_brush is not None else QColor(theme["fg"]))
            painter.drawText(rect.adjusted(8, 0, -8, 0), int(align | Qt.AlignmentFlag.AlignVCenter), text)
        painter.restore()

class _PillIsland(QFrame):
    current_changed = Signal(int)
    def __init__(self, labels: tuple[str, ...], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._labels, self._current = labels, 0
        self.setObjectName("qdPillIsland")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(3, 3, 3, 3)
        outer.setSpacing(0)
        self._track = QFrame()
        self._track.setObjectName("qdPillTrack")
        tl = QHBoxLayout(self._track)
        tl.setContentsMargins(2, 2, 2, 2)
        tl.setSpacing(2)
        self._buttons = _add_seg_buttons(tl, labels, 26, lambda i: self.set_current_index(i, emit=True))
        outer.addWidget(self._track)
        self.apply_theme()
    def current_index(self) -> int: return self._current
    def set_current_index(self, index: int, *, emit: bool = False) -> None:
        clamped = max(0, min(int(index), len(self._buttons) - 1))
        changed = clamped != self._current
        self._current = clamped
        self.apply_theme()
        if emit and changed:
            self.current_changed.emit(clamped)
    def apply_theme(self) -> None:
        t = get_theme()
        self.setStyleSheet(f"QFrame#qdPillIsland {{ background: {t['popover']}; border: 1px solid {t['border']}; border-radius: {RADIUS_BTN}px; }}")
        self._track.setStyleSheet(f"QFrame#qdPillTrack {{ background: {t['sunken']}; border: none; border-radius: {RADIUS_INPUT}px; }}")
        on_qss, off_qss = _seg_btn_qss(t, 11)
        for idx, btn in enumerate(self._buttons):
            btn.setStyleSheet(on_qss if idx == self._current else off_qss)

class _SegmentedChoice(QFrame):
    value_changed = Signal(str)
    def __init__(self, items: Sequence[tuple[str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._values, self._current = [val for _, val in items], 0
        self.setObjectName("qdSegRow")
        self.setFixedHeight(28)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        self._buttons = _add_seg_buttons(lay, [cap for cap, _ in items], 24, self.set_current_index, stretch=1)
        self._apply_style()
    def current_index(self) -> int: return self._current
    def current_value(self) -> str: return self._values[self._current]
    def set_value(self, value: str) -> None: self.set_current_index(self._values.index(value))
    def set_label(self, index: int, text: str) -> None: self._buttons[index].setText(text)
    def set_current_index(self, index: int) -> None:
        if not 0 <= index < len(self._values):
            raise IndexError(index)
        changed = index != self._current
        self._current = index
        self._apply_style()
        if changed:
            self.value_changed.emit(self._values[self._current])
    def _apply_style(self) -> None:
        t = get_theme()
        self.setStyleSheet(f"QFrame#qdSegRow {{ background: {t['sunken']}; border: none; border-radius: {RADIUS_INPUT}px; }}")
        on_qss, off_qss = _seg_btn_qss(t, 6)
        for idx, btn in enumerate(self._buttons):
            btn.setStyleSheet(on_qss if idx == self._current else off_qss)

class _PlotWithPeek(QWidget):
    def __init__(self, plot: VolumeDpView, peek: DesignPeekCard, parent: QWidget | None = None):
        super().__init__(parent)
        self._plot, self._peek = plot, peek
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(plot, 1)
        peek.setParent(self)
        peek.raise_()
    def position_peek(self) -> None:
        self._peek.adjustSize()
        self._peek.move(4, max(4, self.height() - self._peek.height() - 4))
        self._peek.raise_()
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.position_peek()

def _route_args(params: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    cell, nodes = params.get("cell"), params.get("nodes")
    args = dict(
        cases_file=params["file"], mode=params["mode"], arrangement=params["arrangement"],
        cell=None if cell is None else dict(topology=cell[0], L_cell_mm=cell[1], t_wall_mm=cell[2]),
        nodes=None if nodes is None else dict(topologies=nodes["topo"], L_cell_mm=nodes["l"], t_wall_mm=nodes["t"]),
        refine=params["refine"], rho_s_kg_m3=params["rho_s"], k_s_W_mK=params["k_s"],
        prop_model=params["prop_model"], height_m=params["height"],
        jobs=1 if getattr(sys, "frozen", False) else -1,
        max_span_m=params["max_span_m"], max_length_m=params["max_length_m"], output_dir=str(output_dir),
    )
    df_mode = params.get("df_mode", "cfd_smooth")
    if df_mode != "cfd_smooth":
        args["df_mode"] = df_mode
    return args

