from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping, Sequence
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget
from tm1.applications.gui.ui.theme.theme import get_theme

STRIP_HEIGHT = 52
_STATUS_COLOR_KEY: dict[str, str] = {"ok": "ok", "warn": "warn", "err": "err", "run": "accent_fg", "idle": "tert"}

@dataclass(frozen=True)
class ReadoutItem:
    name: str; value: str; unit: str = ""; tone: str = "fg"

@dataclass(frozen=True)
class ReadoutNotice:
    title: str; detail: str; kind: str = "warn"

def _enable_tnum(widget: QWidget) -> None:
    font = widget.font(); font.setFeature(QFont.Tag("tnum"), 1); widget.setFont(font)

def _status_mark(kind: str, tokens: Mapping[str, Any], size: float = 6.5) -> QLabel:
    side = int(size) + 2
    pixmap = QPixmap(side * 3, side * 3); pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap); p.setRenderHint(QPainter.RenderHint.Antialiasing); p.scale(3, 3)
    p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor(tokens[_STATUS_COLOR_KEY[kind]]))
    if kind == "warn":
        p.drawPolygon(QPolygonF([QPointF(side / 2, 1.0), QPointF(side - 1.0, side - 1.4), QPointF(1.0, side - 1.4)]))
    else:
        p.drawEllipse(QPointF(side / 2, side / 2), size / 2, size / 2)
    p.end(); pixmap.setDevicePixelRatio(3)
    lab = QLabel(); lab.setPixmap(pixmap); lab.setFixedSize(side, side); lab.setStyleSheet("background: transparent;")
    return lab

class _VerticalHairline(QWidget):
    def __init__(self, color_hex: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = QColor(color_hex); self.setFixedWidth(1)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)

    def paintEvent(self, event) -> None:
        p = QPainter(self); p.setPen(QPen(self._color, 0.5))
        p.drawLine(QPointF(0.25, 0.0), QPointF(0.25, float(self.height()))); p.end()

def _make_label(text: str, size_px: float, color_hex: str, weight: int = 400) -> QLabel:
    lab = QLabel(text)
    if "<" in text: lab.setTextFormat(Qt.TextFormat.RichText)
    lab.setStyleSheet(f"color: {color_hex}; font-size: {int(round(size_px))}px; font-weight: {weight}; background: transparent;")
    _enable_tnum(lab)
    return lab

def _transparent_box(layout_cls, margins: tuple[int, int, int, int], spacing: int):
    box = QWidget(); box.setStyleSheet("background: transparent;")
    lay = layout_cls(box); lay.setContentsMargins(*margins); lay.setSpacing(spacing)
    return box, lay

class ReadoutStrip(QFrame):
    def __init__(self, items: Sequence[ReadoutItem] = (), *, notice: ReadoutNotice | None = None,
                 stale: bool = False, stale_text: str = "输入已修改", compact: bool = False,
                 tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = {**get_theme(), **(tokens or {})}
        self._items, self._notice = list(items), notice
        self._stale, self._stale_text, self._compact = stale, stale_text, compact
        self.setObjectName("readoutStrip"); self.setFixedHeight(STRIP_HEIGHT)
        self._layout = QHBoxLayout(self); self._layout.setContentsMargins(0, 1, 0, 0); self._layout.setSpacing(0)
        self._rebuild()

    def items(self) -> list[ReadoutItem]: return list(self._items)
    def notice(self) -> ReadoutNotice | None: return self._notice
    def is_stale(self) -> bool: return self._stale
    def set_items(self, items: Sequence[ReadoutItem]) -> None: self._items = list(items); self._rebuild()
    def set_notice(self, notice: ReadoutNotice | None) -> None: self._notice = notice; self._rebuild()
    def set_stale(self, stale: bool, text: str = "输入已修改") -> None: self._stale, self._stale_text = stale, text; self._rebuild()
    def set_compact(self, compact: bool) -> None: self._compact = compact; self._rebuild()
    def apply_theme(self, tokens: Mapping[str, Any]) -> None: self._tokens.update(tokens); self._rebuild()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self); p.setPen(QPen(QColor(self._tokens["border"]), 0.5))
        p.drawLine(QPointF(0.0, 0.25), QPointF(float(self.width()), 0.25)); p.end()

    def _clear_layout(self) -> None:
        while self._layout.count():
            if (w := self._layout.takeAt(0).widget()) is not None: w.hide(); w.setParent(None); w.deleteLater()

    def _rebuild(self) -> None:
        self._clear_layout()
        t, c = self._tokens, self._compact
        self.setStyleSheet(f"QFrame#readoutStrip {{ background: {t['sunken']}; border: none; border-bottom-left-radius: 11px; border-bottom-right-radius: 11px; }}")
        if self._stale:
            pad_h = 12 if c else 16
            box, stl = _transparent_box(QHBoxLayout, (pad_h, 0, pad_h, 0), 6)
            stl.addWidget(_status_mark("warn", t, 6.5)); stl.addWidget(_make_label(self._stale_text, 12.0, t["warn"], 600))
            self._layout.addWidget(box); self._layout.addWidget(_VerticalHairline(t["border"]))
        val_size = 13.5 if c else 14.0
        for idx, item in enumerate(self._items):
            if idx: self._layout.addWidget(_VerticalHairline(t["border"]))
            pad_l = (14 if c else 18) if (idx == 0 and not self._stale) else (12 if c else 16)
            cell, cl = _transparent_box(QVBoxLayout, (pad_l, 6, 12 if c else 18, 6), 1)
            cl.addWidget(_make_label(item.name, 11.0, t["sub"], 500))
            val_row = QHBoxLayout(); val_row.setContentsMargins(0, 0, 0, 0); val_row.setSpacing(4)
            val_row.addWidget(_make_label(item.value, val_size, t.get(item.tone, t["fg"]), 600))
            if item.unit: val_row.addWidget(_make_label(item.unit, 11.0, t["tert"], 400))
            val_row.addStretch(1); cl.addLayout(val_row); self._layout.addWidget(cell)
        self._layout.addStretch(1)
        if self._notice is not None:
            self._layout.addWidget(_VerticalHairline(t["border"]))
            box, nl = _transparent_box(QVBoxLayout, (14 if c else 16, 6, 16 if c else 18, 6), 1)
            head = QHBoxLayout(); head.setContentsMargins(0, 0, 0, 0); head.setSpacing(5)
            head.addWidget(_status_mark(self._notice.kind, t, 6.0))
            head.addWidget(_make_label(self._notice.title, 11.0, t[_STATUS_COLOR_KEY[self._notice.kind]], 600))
            head.addStretch(1); nl.addLayout(head)
            nl.addWidget(_make_label(self._notice.detail, 11.5, t["sub"], 500))
            self._layout.addWidget(box)
        self.update()
