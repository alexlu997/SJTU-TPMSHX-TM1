from __future__ import annotations

import re
from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from tm1.applications.gui.ui.theme.theme import RADIUS_BTN, RADIUS_INPUT, get_theme

_FIELD_WIDTH_DESKTOP, _FIELD_WIDTH_COMPACT = 196, 176
_FLUID_LABELS = {"air": "空气", "water": "水", "sco₂": "sCO₂", "co₂": "CO₂"}
_PHASE_LABELS = {"initial": "初始候选", "iteration": "迭代候选"}
_ALIGN_LV = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
_ALIGN_RV = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter

def _enable_tnum(widget: QWidget) -> None:
    font = widget.font(); font.setFeature(QFont.Tag("tnum"), 1); widget.setFont(font)

def _clear_layout(lay) -> None:
    while lay.count():
        if (w := lay.takeAt(0).widget()) is not None:
            w.hide(); w.setParent(None); w.deleteLater()

def _box(layout_cls=QVBoxLayout, margins=(0, 0, 0, 0), spacing: int = 0, *, bg: str | None = None, parent: QWidget | None = None):
    w = QWidget(parent)
    w.setStyleSheet(f"background: {bg};" if bg else "background: transparent;")
    lay = layout_cls(w)
    lay.setContentsMargins(*margins); lay.setSpacing(spacing)
    return w, lay

def _lbl(text: str, color: str, size: float = 12.5, weight: int = 400, *, wrap: bool = False, rich: bool = False, plain: bool = False, align=None, h: int | None = None, w: int | None = None, pad: str = "", tnum: bool = False) -> QLabel:
    lb = QLabel(text)
    if wrap: lb.setWordWrap(True)
    if rich: lb.setTextFormat(Qt.TextFormat.RichText)
    elif plain: lb.setTextFormat(Qt.TextFormat.PlainText)
    if align is not None: lb.setAlignment(align)
    if h is not None: lb.setFixedHeight(h)
    if w is not None: lb.setFixedWidth(w)
    if tnum: _enable_tnum(lb)
    extra = f" {pad}" if pad else ""
    lb.setStyleSheet(f"color: {color}; font-size: {size:g}px; font-weight: {weight}; background: transparent; border: none;{extra}")
    return lb

def _sec_btn_qss(t: dict[str, Any], *, border_key: str = "border_strong", radius: int = RADIUS_BTN, pad: str = "0 11px", size: str = "12.5px") -> str:
    return (
        f"QPushButton {{ background: {t['panel']}; color: {t['fg']}; border: 1px solid {t[border_key]}; border-radius: {radius}px; padding: {pad}; font-size: {size}; font-weight: 500; }}"
        f"QPushButton:hover {{ background: {t['hover']}; border-color: {t['border_strong']}; }}"
        f"QPushButton:disabled {{ color: {t['tert']}; border-color: {t['border']}; }}"
    )

def _mk_btn(text: str, qss: str, *, h: int = 30, enabled: bool = True, tip: str = "", ico=None, slot=None, parent: QWidget | None = None) -> QPushButton:
    btn = QPushButton(text, parent); btn.setFixedHeight(h); btn.setEnabled(enabled)
    btn.setCursor(Qt.CursorShape.PointingHandCursor); btn.setStyleSheet(qss)
    if tip: btn.setToolTip(tip)
    if ico is not None: btn.setIcon(ico); btn.setIconSize(QSize(13, 13))
    if slot is not None: btn.clicked.connect(slot)
    return btn

def _spin_qss(t: dict[str, Any]) -> str:
    return (
        f"QAbstractSpinBox {{ background: {t['inp_bg']}; color: {t['inp_fg']}; font-family: {t['mono_family']}; border: 1px solid {t['inp_border']}; border-radius: {RADIUS_INPUT}px; padding: 2px 6px; font-size: 12px; }}"
        f"QAbstractSpinBox:focus {{ border: 1.5px solid {t['inp_focus']}; }}"
        "QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { subcontrol-origin: border; width: 0px; height: 0px; border: none; }"
    )

def _combo_qss(t: dict[str, Any], size: str = "12.5px", pad: str = "2px 8px") -> str:
    return f"QComboBox {{ background: {t['inp_bg']}; color: {t['inp_fg']}; border: 1px solid {t['inp_border']}; border-radius: {RADIUS_INPUT}px; padding: {pad}; font-size: {size}; }}"

class _Hairline(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(1); self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, event) -> None:
        p = QPainter(self); p.setPen(QPen(QColor(get_theme()["border"]), 0.5)); p.drawLine(QPointF(0.0, 0.25), QPointF(float(self.width()), 0.25)); p.end()

class _CrispPanel(QFrame):
    def __init__(self, radius: float = 11.0, bg_key: str = "panel", parent: QWidget | None = None):
        super().__init__(parent)
        self._radius, self._bg_key = radius, bg_key
        self.setStyleSheet("background: transparent; border: none;")

    def paintEvent(self, event) -> None:
        theme = get_theme(); p = QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(theme[self._bg_key])); p.setPen(QPen(QColor(theme["border"]), 0.5))
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0), self._radius, self._radius); p.end()

class _OptPillIsland(QFrame):
    current_changed = Signal(int)

    def __init__(self, labels: tuple[str, ...], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._current, self._buttons = 0, []
        self.setObjectName("optPillIsland"); self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        outer = QHBoxLayout(self); outer.setContentsMargins(3, 3, 3, 3); outer.setSpacing(0)
        self._track = QFrame(); self._track.setObjectName("optPillTrack")
        tl = QHBoxLayout(self._track); tl.setContentsMargins(2, 2, 2, 2); tl.setSpacing(2)
        for idx, text in enumerate(labels):
            btn = QPushButton(text); btn.setFixedHeight(26); btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, i=idx: self._pick(i)); self._buttons.append(btn); tl.addWidget(btn)
        outer.addWidget(self._track); self.apply_theme()

    def _pick(self, idx: int) -> None:
        if 0 <= idx < len(self._buttons) and self._buttons[idx].isEnabled(): self.set_current_index(idx, emit=True)

    def set_tab_enabled(self, idx: int, enabled: bool) -> None:
        if 0 <= idx < len(self._buttons):
            self._buttons[idx].setEnabled(bool(enabled))
            self._buttons[idx].setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor)

    def set_current_index(self, idx: int, *, emit: bool = False) -> None:
        clamped = max(0, min(int(idx), len(self._buttons) - 1))
        changed, self._current = clamped != self._current, clamped
        self.apply_theme()
        if emit and changed: self.current_changed.emit(clamped)

    def apply_theme(self) -> None:
        t = get_theme()
        self.setStyleSheet(f"QFrame#optPillIsland {{ background: {t['popover']}; border: 1px solid {t['border']}; border-radius: {RADIUS_BTN}px; }}")
        self._track.setStyleSheet(f"QFrame#optPillTrack {{ background: {t['sunken']}; border: none; border-radius: {RADIUS_INPUT}px; }}")
        on_qss = f"QPushButton {{ background: {t['seg_on']}; color: {t['fg']}; border: 1px solid {t['border']}; border-radius: 5px; padding: 0 11px; font-size: 12px; font-weight: 600; }}"
        off_qss = f"QPushButton {{ background: transparent; color: {t['sub']}; border: none; border-radius: 5px; padding: 0 11px; font-size: 12px; font-weight: 400; }} QPushButton:hover {{ color: {t['fg']}; }} QPushButton:disabled {{ color: {t['tert']}; }}"
        for idx, btn in enumerate(self._buttons): btn.setStyleSheet(on_qss if idx == self._current else off_qss)


def _soft_break_tokens(text: str) -> str:
    return re.sub(r"[\x21-\x7e]{17,}", lambda m: "\u200b".join(m.group(0)[i:i + 16] for i in range(0, len(m.group(0)), 16)), text)

def _research_policy_label(report):
    labels = (["允许 Nu-Re 外推"] if report.get("mass_requirements", {}).get("allow_nu_re_extrapolation") else []) + ([f"允许低 Re 死角，单侧热量占比上限 {100 * report['max_low_re_heat_share']:g}%"] if report.get("allow_low_re_corners") else [])
    return "，".join(labels)

def _termination_label(report):
    label = {"completed": "完成", "cancelled": "已取消", "paused": "已暂停", "failed": "失败"}.get(report["status"], "运行中")
    if report["status"] == "completed" and report.get("stop_reason") == "mass_lower_bound": label += "：达到模型质量下界"
    if policy := _research_policy_label(report): label += f"（本任务{policy}）"
    return label
