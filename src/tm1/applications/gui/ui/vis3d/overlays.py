from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import matplotlib as mpl
from matplotlib.ticker import MaxNLocator
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QTextDocument
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from tm1.applications.gui.ui.theme.colormap_popover import CURATED_COLORMAPS
from tm1.applications.gui.ui.theme.symbols import MINUS, SYM
from tm1.applications.gui.ui.theme.theme import get_theme
from tm1.applications.gui.ui.theme.typography import FONT_FAMILIES, SCREEN_CHART_FAMILIES, matplotlib_font_families
from tm1.applications.gui.ui.vis3d.constants import field_tick_format

COLORBAR_WIDTH = 112
COLORBAR_HEIGHT = 460

def _font_families(*, export: bool) -> list[str]:
    if export and (families := list(matplotlib_font_families())):
        return families
    return list(dict.fromkeys((*SCREEN_CHART_FAMILIES, *FONT_FAMILIES)))

def _make_font(pixel_size: int, *, export: bool, weight: QFont.Weight | None = None, tnum: bool = False) -> QFont:
    font = QFont()
    font.setFamilies(_font_families(export=export))
    font.setPixelSize(pixel_size)
    if weight is not None:
        font.setWeight(weight)
    if tnum:
        font.setFeature(QFont.Tag("tnum"), 1)
    return font

def _enable_tnum(widget: QWidget) -> None:
    font = widget.font()
    font.setFeature(QFont.Tag("tnum"), 1)
    widget.setFont(font)

def _dot_pixmap(color_hex: str, diameter: float) -> QPixmap:
    side = int(diameter) + 3
    pm = QPixmap(side * 3, side * 3)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(3, 3)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color_hex))
    p.drawEllipse(QPointF(side / 2.0, side / 2.0), diameter / 2.0, diameter / 2.0)
    p.end()
    pm.setDevicePixelRatio(3)
    return pm

def _set_dot(label: QLabel, color_hex: str, diameter: float) -> None:
    pm = _dot_pixmap(color_hex, diameter)
    dpr = pm.devicePixelRatio()
    label.setPixmap(pm)
    label.setFixedSize(int(pm.width() / dpr), int(pm.height() / dpr))

def _hlay(parent: QWidget, margins: tuple[int, int, int, int] = (0, 0, 0, 0), spacing: int = 0) -> QHBoxLayout:
    lay = QHBoxLayout(parent)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return lay

def _text_qss(color: str, size: float, weight: int = 500) -> str:
    return f"color: {color}; font-size: {size}px; font-weight: {weight}; background: transparent;"

def _format_unit(unit: str) -> str:
    clean = unit.strip()
    return "" if not clean else (clean if clean.startswith("[") and clean.endswith("]") else f"[{clean}]")

def _fmt_iso(val: float, spec: str) -> str:
    text = spec.format(val)
    if text.startswith("-") and set(text[1:]) <= {"0", "."}:
        text = text[1:]
    return text.replace("-", MINUS)

def colorbar_ticks(lo: float, hi: float, *, end_fmt: str | None = None, mid_fmt: str | None = None) -> list[tuple[float, str, bool]]:
    span = hi - lo
    if not (math.isfinite(lo) and math.isfinite(hi)) or span <= max(abs(lo), abs(hi), 1.0) * 2e-6:
        return [(lo, _fmt_iso(lo, end_fmt or "{:g}"), True)]
    raw_inner = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    inner = [float(tick) for tick in raw_inner if lo + 0.09 * span < tick < hi - 0.09 * span]
    values, last = [hi, *reversed(inner), lo], len(inner) + 1
    if end_fmt is not None or mid_fmt is not None:
        e_fmt, m_fmt = end_fmt or "{:g}", mid_fmt or (end_fmt or "{:g}")
        return [(v, _fmt_iso(v, e_fmt if i in (0, last) else m_fmt), i in (0, last)) for i, v in enumerate(values)]
    if span >= 50.0:
        end_digits, mid_digits = 1, 0
    elif span >= 5.0:
        end_digits, mid_digits = 2, 1
    elif span >= 0.05:
        end_digits, mid_digits = 3, 2
    else:
        end_digits = mid_digits = max(1, int(field_tick_format((lo, hi)).split(".")[1][:-1]))
    while True:
        e_fmt, m_fmt = f"{{:.{end_digits}f}}", f"{{:.{mid_digits}f}}"
        labels = [_fmt_iso(v, e_fmt if i in (0, last) else m_fmt) for i, v in enumerate(values)]
        if len(set(labels)) == len(labels) or end_digits >= 8:
            break
        end_digits += 1
        mid_digits = min(end_digits, mid_digits + 1)
    return [(v, lbl, i in (0, last)) for i, (v, lbl) in enumerate(zip(values, labels))]

def _format_triangles(count: int) -> str:
    return f"{count / 1e6:.2f} M 三角面" if count >= 100_000 else (f"{count / 1e3:.1f} k 三角面" if count >= 1_000 else f"{count} 三角面")

def _segment_intersects_rect(p0: tuple[float, float], p1: tuple[float, float], rect: QRect, pad: int = 0) -> bool:
    x0, y0 = p0
    dx, dy, t0, t1 = p1[0] - x0, p1[1] - y0, 0.0, 1.0
    for p, q in ((-dx, x0 - float(rect.left() - pad)), (dx, float(rect.right() + pad) - x0),
                 (-dy, y0 - float(rect.top() - pad)), (dy, float(rect.bottom() + pad) - y0)):
        if abs(p) < 1e-12:
            if q < 0.0: return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1: return False
                t0 = max(t0, r)
            else:
                if r < t0: return False
                t1 = min(t1, r)
    return t0 <= t1

def _overlap_area(a: QRect, b: QRect) -> int:
    inter = a.intersected(b)
    return 0 if inter.isEmpty() else inter.width() * inter.height()

class _VerticalHairline(QWidget):
    def __init__(self, color_hex: str, height: int = 16, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = QColor(color_hex)
        self.setFixedSize(1, height)
    def set_color(self, color_hex: str) -> None:
        self._color = QColor(color_hex); self.update()
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setPen(QPen(self._color, 0.5))
        p.drawLine(QPointF(0.25, 0.0), QPointF(0.25, float(self.height())))
        p.end()

class _ThinProgressBar(QWidget):
    def __init__(self, tokens: Mapping[str, Any], width: int = 104, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._progress, self._tokens = 0.0, dict(tokens)
        self.setFixedSize(width, 6)
    def set_progress(self, fraction: float) -> None:
        self._progress = max(0.0, min(1.0, float(fraction))); self.update()
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens); self.update()
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(self._tokens["sunken"]))
        p.drawRoundedRect(QRectF(0.0, 1.0, float(self.width()), 4.0), 2.0, 2.0)
        if (fill_w := float(self.width()) * self._progress) > 0.0:
            p.setBrush(QColor(self._tokens["accent"]))
            p.drawRoundedRect(QRectF(0.0, 1.0, fill_w, 4.0), 2.0, 2.0)
        p.end()

class _OverlayCard(QFrame):
    _card_radius = 9.0
    _card_border_key = "border"
    def __init__(self, obj_name: str, *, pass_mouse: bool = False, fixed_max: bool = True,
                 tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = {**get_theme(), **(tokens or {})}
        self.setObjectName(obj_name)
        if pass_mouse:
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        if fixed_max:
            self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    def _paint_card_bg(self, p: QPainter) -> None:
        p.setBrush(QColor(self._tokens["popover"]))
        p.setPen(QPen(QColor(self._tokens[self._card_border_key]), 0.5))
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0), self._card_radius, self._card_radius)
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_card_bg(p)
        p.end()

class StudioColorbarCard(_OverlayCard):
    _card_radius = 11.0
    def __init__(
        self, symbol_html: str = SYM["T_fA"], unit: str = "K", vmin: float = 300.0, vmax: float = 400.0,
        colormap: str = "coolwarm", *, end_fmt: str | None = None, mid_fmt: str | None = None,
        tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None,
    ) -> None:
        super().__init__("studioColorbarCard", pass_mouse=True, fixed_max=False, tokens=tokens, parent=parent)
        self._validate_colormap(colormap)
        self._symbol_html, self._unit = symbol_html, _format_unit(unit)
        self._vmin, self._vmax, self._colormap = float(vmin), float(vmax), colormap
        self._end_fmt, self._mid_fmt, self._export_mode = end_fmt, mid_fmt, False
        self.setFixedSize(COLORBAR_WIDTH, COLORBAR_HEIGHT)
    def colormap(self) -> str: return self._colormap
    def value_range(self) -> tuple[float, float]: return (self._vmin, self._vmax)
    def tick_labels(self) -> list[str]:
        return [lbl for _v, lbl, _e in colorbar_ticks(self._vmin, self._vmax, end_fmt=self._end_fmt, mid_fmt=self._mid_fmt)]
    def set_export_mode(self, enabled: bool) -> None:
        self._export_mode = bool(enabled); self.update()
    def set_spec(
        self, symbol_html: str, unit: str, vmin: float, vmax: float, colormap: str | None = None,
        *, end_fmt: str | None = None, mid_fmt: str | None = None,
    ) -> None:
        if colormap is not None:
            self._validate_colormap(colormap)
            self._colormap = colormap
        self._symbol_html, self._unit = symbol_html, _format_unit(unit)
        self._vmin, self._vmax, self._end_fmt, self._mid_fmt = float(vmin), float(vmax), end_fmt, mid_fmt
        self.update()
    def set_range(self, vmin: float, vmax: float) -> None:
        self._vmin, self._vmax = float(vmin), float(vmax); self.update()
    def set_colormap(self, name: str) -> None:
        self._validate_colormap(name); self._colormap = name; self.update()
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens); self.update()
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h, t = float(self.width()), float(self.height()), self._tokens
        self._paint_card_bg(p)
        doc = QTextDocument()
        doc.setDocumentMargin(0)
        doc.setDefaultFont(_make_font(14, export=self._export_mode, weight=QFont.Weight.DemiBold))
        fam = ",".join(f"'{f}'" for f in _font_families(export=self._export_mode))
        doc.setHtml(f'<div style="color:{t["fg"]}; font-family:{fam}; font-size:14px; font-weight:600; white-space:nowrap;">{self._symbol_html}</div>')
        p.save()
        p.translate(15.0, 11.0 + max(0.0, (22.0 - doc.size().height()) / 2.0))
        doc.drawContents(p)
        p.restore()
        if self._unit:
            p.setFont(_make_font(11, export=self._export_mode))
            p.setPen(QColor(t["tert"]))
            p.drawText(QRectF(15.0, 12.0, w - 30.0, 19.0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._unit)
        p.setPen(QPen(QColor(t["border"]), 0.5))
        p.drawLine(QPointF(15.0, 41.0), QPointF(w - 15.0, 41.0))
        bx, by, bw, bh = 16.0, 56.0, 16.0, max(40.0, h - 76.0)
        cmap, grad = mpl.colormaps[self._colormap], QLinearGradient(bx, by, bx, by + bh)
        for idx in range(33):
            r, g, b, _ = cmap(1.0 - idx / 32)
            grad.setColorAt(idx / 32, QColor.fromRgbF(r, g, b))
        bar_path = QPainterPath()
        bar_path.addRoundedRect(QRectF(bx, by, bw, bh), 4.5, 4.5)
        p.fillPath(bar_path, QBrush(grad))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(t["border_strong"]), 0.5))
        p.drawPath(bar_path)
        lo, hi = self._vmin, self._vmax
        span = hi - lo
        ticks = colorbar_ticks(lo, hi, end_fmt=self._end_fmt, mid_fmt=self._mid_fmt)
        f_end = _make_font(13, export=self._export_mode, weight=QFont.Weight.DemiBold, tnum=True)
        f_mid = _make_font(12, export=self._export_mode, tnum=True)
        tx0 = bx + bw + 6.0
        for val, txt, is_end in ticks:
            yy = by + (0.5 if len(ticks) == 1 else (hi - val) / span) * bh
            p.setPen(QPen(QColor(t["fg" if is_end else "border_strong"]), 0.85 if is_end else 0.55))
            p.drawLine(QPointF(tx0, yy), QPointF(tx0 + (5.5 if is_end else 3.5), yy))
            p.setFont(f_end if is_end else f_mid)
            p.setPen(QColor(t["fg" if is_end else "tert"]))
            p.drawText(QRectF(tx0 + 8.0, yy - 9.0, w - tx0 - 20.0, 18.0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, txt)
        p.end()
    @staticmethod
    def _validate_colormap(name: str) -> None:
        if name not in CURATED_COLORMAPS:
            raise ValueError(f"Unsupported colormap {name!r}; expected one of {CURATED_COLORMAPS}")

@dataclass(frozen=True)
class PortAnchor:
    key: str; label: str; side: str; outer: tuple[float, float]
    inner: tuple[float, float] | None = None; visible: bool = True

class PortChip(_OverlayCard):
    _card_radius = 7.0
    _card_border_key = "border_strong"
    def __init__(self, label: str, side: str = "A", tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__("portChip", pass_mouse=True, tokens=tokens, parent=parent)
        self._side, self._export_mode = side, False
        lay = _hlay(self, (8, 3, 9, 3), 6)
        self._dot = QLabel()
        self._dot.setStyleSheet("background: transparent;")
        self._label = QLabel(label)
        _enable_tnum(self._label)
        lay.addWidget(self._dot); lay.addWidget(self._label)
        self.apply_theme(self._tokens)
    def set_label(self, text: str) -> None:
        self._label.setText(text); self.adjustSize()
    def set_side(self, side: str) -> None:
        self._side = side; self._refresh_dot()
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens)
        self._apply_label_style(export=self._export_mode)
        self._refresh_dot()
        self.adjustSize(); self.update()
    def set_export_mode(self, enabled: bool) -> None:
        self._export_mode = bool(enabled)
        self._apply_label_style(export=self._export_mode)
        self.adjustSize(); self.update()
    def _apply_label_style(self, *, export: bool) -> None:
        fam = ",".join(f"'{f}'" for f in _font_families(export=export))
        self._label.setStyleSheet(f"color: {self._tokens['fg']}; font-family: {fam}; font-size: 12px; font-weight: 600; background: transparent;")
    def _refresh_dot(self) -> None:
        _set_dot(self._dot, self._tokens["inlet_a" if self._side == "A" else "inlet_b"], 6.5)

def place_port_chip(
    outer: tuple[float, float], chip_size: QSize | tuple[int, int], viewport_size: QSize | tuple[int, int], *,
    inner: tuple[float, float] | None = None, obstacles: Sequence[QRect] = (),
    margins: tuple[int, int, int, int] = (16, 68, 16, 68), gap: int = 12, arrow_clearance: int = 4,
) -> QRect:
    tw, th = (chip_size.width(), chip_size.height()) if isinstance(chip_size, QSize) else (int(chip_size[0]), int(chip_size[1]))
    vw, vh = (viewport_size.width(), viewport_size.height()) if isinstance(viewport_size, QSize) else (int(viewport_size[0]), int(viewport_size[1]))
    ox, oy = float(outer[0]), float(outer[1])
    ml, mt, mr, mb = margins
    safe = QRect(ml, mt, max(tw, vw - ml - mr), max(th, vh - mt - mb))
    ref = inner if inner is not None else (vw * 0.5, vh * 0.5)
    dx, dy = ox - float(ref[0]), oy - float(ref[1])
    left_r = QRect(int(round(ox - tw - gap)), int(round(oy - th / 2.0)), tw, th)
    right_r = QRect(int(round(ox + gap)), int(round(oy - th / 2.0)), tw, th)
    above_r = QRect(int(round(ox - tw / 2.0)), int(round(oy - th - gap)), tw, th)
    below_r = QRect(int(round(ox - tw / 2.0)), int(round(oy + gap)), tw, th)
    if abs(dx) >= abs(dy):
        edge_x = int(round(ox - tw)) if dx >= 0.0 else int(round(ox))
        candidates = [
            left_r if dx < 0.0 else right_r, *((above_r, below_r) if dy <= 0.0 else (below_r, above_r)),
            QRect(edge_x, int(round(oy - th - gap)), tw, th), QRect(edge_x, int(round(oy + gap)), tw, th),
        ]
    else:
        candidates = [above_r if dy < 0.0 else below_r, *((right_r, left_r) if dx >= 0.0 else (left_r, right_r))]
    for obs in obstacles:
        for base in (above_r, below_r):
            if _overlap_area(base, obs) > 0:
                candidates.extend((QRect(obs.left() - tw - 8, base.top(), tw, th), QRect(obs.right() + 9, base.top(), tw, th)))
    def _clamped(r: QRect) -> QRect:
        return QRect(max(safe.left(), min(safe.right() - tw + 1, r.left())), max(safe.top(), min(safe.bottom() - th + 1, r.top())), tw, th)
    def _hits_arrow(r: QRect) -> bool:
        if inner is None:
            return r.adjusted(-arrow_clearance, -arrow_clearance, arrow_clearance, arrow_clearance).contains(int(round(ox)), int(round(oy)))
        return _segment_intersects_rect(inner, outer, r, pad=arrow_clearance)
    best_rect, best_score = _clamped(candidates[0]), None
    for rank, raw in enumerate(candidates):
        for shifted, cand in ((0, raw), (1, _clamped(raw))):
            out_pen = max(0, safe.left() - cand.left()) + max(0, cand.right() - safe.right()) + max(0, safe.top() - cand.top()) + max(0, cand.bottom() - safe.bottom())
            score = (1 if _hits_arrow(cand) else 0, sum(_overlap_area(cand, obs) for obs in obstacles), out_pen, rank * 2 + shifted)
            if best_score is None or score < best_score:
                best_score, best_rect = score, cand
            if score[:3] == (0, 0, 0):
                return cand
    return best_rect

class PortChipOverlay(QWidget):
    def __init__(self, tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = {**get_theme(), **(tokens or {})}
        self._anchors: list[PortAnchor] = []
        self._chips: dict[str, PortChip] = {}
        self._obstacles: list[QRect] = []
        self._margins: tuple[int, int, int, int] = (16, 68, 16, 68)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    def set_anchors(self, anchors: Sequence[PortAnchor]) -> None:
        self._anchors = list(anchors)
        active = {a.key for a in self._anchors}
        for key in list(self._chips):
            if key not in active:
                self._chips.pop(key).deleteLater()
        for a in self._anchors:
            chip = self._chips.get(a.key)
            if chip is None:
                chip = PortChip(a.label, a.side, tokens=self._tokens, parent=self)
                self._chips[a.key] = chip
            else:
                chip.set_label(a.label); chip.set_side(a.side)
            chip.setVisible(a.visible)
        self._relayout()
    def set_obstacles(self, rects: Sequence[QRect]) -> None:
        self._obstacles = [QRect(r) for r in rects]; self._relayout()
    def set_safe_margins(self, left: int, top: int, right: int, bottom: int) -> None:
        self._margins = (int(left), int(top), int(right), int(bottom)); self._relayout()
    def chip_geometries(self) -> dict[str, QRect]:
        return {k: c.geometry() for k, c in self._chips.items() if not c.isHidden()}
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens)
        for chip in self._chips.values():
            chip.apply_theme(self._tokens)
        self._relayout()
    def set_export_mode(self, enabled: bool) -> None:
        for chip in self._chips.values():
            chip.set_export_mode(enabled)
        self._relayout()
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event); self._relayout()
    def _relayout(self) -> None:
        if self.width() <= 0 or self.height() <= 0:
            return
        placed, vp = list(self._obstacles), self.size()
        for a in self._anchors:
            chip = self._chips.get(a.key)
            if chip is None or not a.visible:
                continue
            chip.adjustSize()
            rect = place_port_chip(a.outer, chip.size(), vp, inner=a.inner, obstacles=placed, margins=self._margins)
            chip.setGeometry(rect)
            placed.append(rect.adjusted(-4, -4, 4, 4))

class LatticeProgressCard(_OverlayCard):
    cancel_requested = Signal()
    def __init__(self, *, tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__("latticeProgressCard", tokens=tokens, parent=parent)
        lay = _hlay(self, (11, 5, 8, 5), 9)
        self._dot = QLabel(); self._dot.setStyleSheet("background: transparent;")
        self._title_label, self._detail_label = QLabel("构建晶格"), QLabel()
        _enable_tnum(self._detail_label)
        self._bar = _ThinProgressBar(self._tokens, width=104)
        self._sep = _VerticalHairline(self._tokens["border"], height=16)
        self._cancel_btn = QPushButton("取消")
        self._cancel_btn.setObjectName("latticeCancelButton")
        self._cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_btn.clicked.connect(self.cancel_requested.emit)
        for w in (self._dot, self._title_label, self._detail_label, self._bar, self._sep, self._cancel_btn):
            lay.addWidget(w)
        self.apply_theme(self._tokens)
    def detail(self) -> str: return self._detail_label.text()
    def set_stage(self, domain_label: str, stage_label: str, step: int, total: int) -> None:
        self._detail_label.setText(f"{domain_label} · {stage_label} {step}/{total}")
        self._bar.set_progress(step / total); self.adjustSize()
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens)
        t = self._tokens
        _set_dot(self._dot, t["accent_fg"], 6.5)
        self._title_label.setStyleSheet(_text_qss(t["fg"], 12.5, 600))
        self._detail_label.setStyleSheet(_text_qss(t["sub"], 12, 500))
        self._bar.apply_theme(t); self._sep.set_color(t["border"])
        self._cancel_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {t['sub']}; min-height: 24px; "
            f"max-height: 24px; padding: 0 8px; font-size: 12px; border-radius: 6px; }} "
            f"QPushButton:hover {{ background: {t['sunken']}; color: {t['fg']}; }}"
        )
        self.adjustSize(); self.update()

class LatticeDomainCard(_OverlayCard):
    def __init__(self, *, tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__("latticeDomainCard", pass_mouse=True, tokens=tokens, parent=parent)
        lay = _hlay(self, (10, 5, 11, 5), 8)
        self._domain_label, self._rule_label = QLabel(), QLabel()
        self._rule_label.setTextFormat(Qt.TextFormat.RichText)
        self._sep1, self._sep2, self._tri_label = QLabel("·"), QLabel("·"), QLabel()
        _enable_tnum(self._tri_label)
        self._cache_box = QWidget(); self._cache_box.setStyleSheet("background: transparent;")
        c_lay = _hlay(self._cache_box, spacing=5)
        self._cache_dot = QLabel(); self._cache_dot.setStyleSheet("background: transparent;")
        self._cache_label = QLabel("已缓存")
        c_lay.addWidget(self._cache_dot); c_lay.addWidget(self._cache_label)
        for w in (self._domain_label, self._rule_label, self._sep1, self._tri_label, self._sep2, self._cache_box):
            lay.addWidget(w)
        self.apply_theme(self._tokens)
    def set_domain_info(self, domain_name: str, rule_html: str, triangles: int, *, cached: bool) -> None:
        self._domain_label.setText(domain_name)
        self._rule_label.setText(rule_html)
        self._tri_label.setText(_format_triangles(triangles))
        self._sep2.setVisible(cached); self._cache_box.setVisible(cached)
        self.adjustSize()
    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens)
        t = self._tokens
        self._domain_label.setStyleSheet(_text_qss(t["fg"], 12.5, 600))
        sub_qss, sep_qss = _text_qss(t["sub"], 12.5, 500), _text_qss(t["tert"], 12.5, 500)
        for w in (self._rule_label, self._tri_label, self._cache_label): w.setStyleSheet(sub_qss)
        for w in (self._sep1, self._sep2): w.setStyleSheet(sep_qss)
        _set_dot(self._cache_dot, t["ok"], 6.0)
        self.adjustSize(); self.update()
