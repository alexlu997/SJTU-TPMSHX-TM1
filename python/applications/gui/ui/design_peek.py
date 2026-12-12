"""Quick Design floating peek card and Optimization selected-design drawer content."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from PySide6.QtCore import QByteArray, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from tm1.applications.gui.ui.symbols import SYM, val_unit
from tm1.applications.gui.ui.theme import get_theme

# Minimum widths of the Rule A value column. The text sets a larger width when it needs more space.
_FIELD_WIDTH_DESKTOP = 168
_FIELD_WIDTH_COMPACT = 150
# Minimum widths of the front-list ID, primary, and secondary columns.
_FRONT_COLUMN_WIDTHS = (28, 60, 72)
# The dot track becomes narrower to this width when the front-list text needs the space.
_TRACK_MIN_WIDTH = 12
# A width that is larger than any single line in the drawer.
_ONE_LINE_PROBE = 4096

_STATUS_COLOR_KEY: dict[str, str] = {
    "ok": "ok",
    "warn": "warn",
    "err": "err",
    "run": "accent_fg",
    "idle": "tert",
}

_TAG_LABELS: dict[str, str] = {
    "min-V": "最小体积",
    "min-wt": "最轻",
    "min-dP": "最小压损",
}

_ICON_PATHS: dict[str, str] = {
    "upload": (
        '<path d="M12 3v12"/><path d="m17 8-5-5-5 5"/>'
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
    ),
    "download": (
        '<path d="M12 15V3"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<path d="m7 10 5 5 5-5"/>'
    ),
    "chevr": '<path d="m9 18 6-6-6-6"/>',
}


@dataclass(frozen=True)
class PeekDesignData:
    """Plain-value Quick Design summary shown in ``DesignPeekCard``."""

    index: int
    topo: str
    l_mm: float
    t_mm: float
    V_m3: float
    weight_kg: float
    dP_hot_max: float
    dP_cold_max: float
    Re_hot_max: float
    Re_cold_max: float
    tags: Sequence[str] = ()
    validity_kind: str = "ok"
    validity_text: str = "域内"


@dataclass(frozen=True)
class ObjectiveCell:
    """Single objective readout cell inside ``SelectedDesignPanel``."""

    label: str
    value: str
    tone: str = "fg"


@dataclass(frozen=True)
class SpecRow:
    """Key-value specification row inside ``SelectedDesignPanel``."""

    label: str
    value: str
    status_kind: str | None = None
    tone: str = "fg"


@dataclass(frozen=True)
class FrontListItem:
    """Single clickable row in the dot-track Pareto or candidate front list."""

    index: int
    primary_value: float
    primary_text: str
    secondary_text: str
    secondary_tone: str = "sub"


@dataclass(frozen=True)
class ConditionCell:
    """Single operating condition entry in the condition grid."""

    condition_id: str
    mass_flow_a_kg_s: float | None = None
    mass_flow_b_kg_s: float | None = None
    detail_text: str = ""


@dataclass(frozen=True)
class SelectedQuickDesignData:
    """Plain-value Quick Design snapshot shown in the ``所选设计`` drawer tab."""

    title_html: str
    tags: Sequence[str] = ()
    objectives: tuple[ObjectiveCell, ObjectiveCell] = (
        ObjectiveCell("芯体体积", "—"),
        ObjectiveCell("重量", "—"),
    )
    spec_rows: Sequence[SpecRow] = ()
    case_rows: Sequence[tuple[str, str]] = ()


@dataclass(frozen=True)
class SelectedDesignData:
    """Plain-value snapshot rendered by ``SelectedDesignPanel``."""

    index: int
    objectives: tuple[ObjectiveCell, ObjectiveCell]
    spec_rows: Sequence[SpecRow] = ()
    front_items: Sequence[FrontListItem] = ()
    conditions: Sequence[ConditionCell] = ()
    tag: str = "Pareto 前沿"
    front_title: str = "前沿方案"
    front_sort_label: str = "压降比 ↑"
    objective_mode: str = "mean"
    imported_conditions: bool = False
    can_load: bool = True
    can_export: bool = True


def format_objective_summary(
    n_conditions: int,
    objective_mode: str = "mean",
    *,
    imported: bool = False,
) -> str:
    """Format the locked objective wording for optimization drawers."""
    if objective_mode in ("mass", "mass_requirements"):
        return "逐项达标"
    if not imported and n_conditions <= 1:
        return "当前工况"
    return f"{n_conditions} 工况均值"


def _render_icon(name: str, color: str, size: int = 14, stroke: float = 1.65) -> QIcon:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="{stroke}" stroke-linecap="round" '
        f'stroke-linejoin="round">{_ICON_PATHS[name]}</svg>'
    )
    renderer = QSvgRenderer(QByteArray(svg.encode()))
    pixmap = QPixmap(size * 3, size * 3)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(3)
    return QIcon(pixmap)


def _enable_tnum(widget: QWidget) -> None:
    font = widget.font()
    font.setFeature(QFont.Tag("tnum"), 1)
    widget.setFont(font)


class _ConditionName(QLabel):
    """Wrap a plain condition ID even when it has no spaces."""

    _flags = Qt.TextFlag.TextWrapAnywhere | Qt.AlignmentFlag.AlignLeading | Qt.AlignmentFlag.AlignVCenter

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self.fontMetrics().height())

    def heightForWidth(self, width: int) -> int:
        return self.fontMetrics().boundingRect(0, 0, max(1, width), 0, self._flags, self.text()).height()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        self.style().drawItemText(painter, self.contentsRect(), self._flags, self.palette(),
                                  self.isEnabled(), self.text(), self.foregroundRole())


class _WrapLabel(QLabel):
    """Word-wrapped label that keeps its text on one line when the layout gives it the space."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setWordWrap(True)
        self._line_hint: tuple[tuple[str, str], QSize] | None = None

    def sizeHint(self) -> QSize:
        key = (self.text(), self.font().key())
        if self._line_hint is None or self._line_hint[0] != key:
            # Find the smallest width that keeps the text on the lines of an unlimited width.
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
    """Give each widget in a column the widest text width of that column, and return the widths.

    Call this after the widgets are in the panel, so that their style sheet fonts apply.
    """
    widths = []
    for widgets, minimum in zip(columns, minimums, strict=True):
        for widget in widgets:
            widget.ensurePolished()
        width = max((minimum, *(widget.sizeHint().width() for widget in widgets)))
        for widget in widgets:
            widget.setMinimumWidth(width)
        widths.append(width)
    return widths


def _add_spec_rows(
    panel_layout: QVBoxLayout, rows: Sequence[SpecRow], field_w: int, tokens: Mapping[str, Any]
) -> None:
    """Add the key-value rows with one aligned value column under Alignment Rule A.

    A status row can show a long message, for example a list of validity warnings.
    Its message wraps in the value column. The other values set the width of the value column.
    A field label wraps when the row is too narrow. A row with wrapped text becomes taller.
    """
    t = tokens
    spec_block = QWidget()
    spec_block.setStyleSheet("background: transparent;")
    sv = QVBoxLayout(spec_block)
    sv.setContentsMargins(0, 0, 0, 0)
    sv.setSpacing(0)
    holders: list[QWidget] = []
    wrapped: list[QWidget] = []
    for idx, row in enumerate(rows):
        if idx:
            sv.addWidget(_inset_hairline(t["border"], left=16, right=0))
        wrap = row.status_kind is not None
        rw = QWidget()
        rw.setStyleSheet("background: transparent;")
        rw.setMinimumHeight(28)
        rl = QHBoxLayout(rw)
        rl.setContentsMargins(16, 5, 16, 5)
        rl.setSpacing(8)
        rl.addWidget(_make_label(row.label, 12.5, t["sub"], weight=400, label_type=_WrapLabel), 1)

        holder = QWidget()
        holder.setStyleSheet("background: transparent;")
        hl = QHBoxLayout(holder)
        hl.setContentsMargins(8, 0, 0, 0)
        hl.setSpacing(6)
        val_color = t.get(row.tone, t["fg"])
        if wrap:
            hl.addWidget(_status_mark(row.status_kind, t, size=6.5))
            value = _make_label(row.value, 12.5, val_color, weight=500, label_type=_WrapLabel)
            value.setTextFormat(Qt.TextFormat.PlainText)
            hl.addWidget(value, 1)
        else:
            hl.addWidget(_make_label(row.value, 12.5, val_color, weight=400))
            hl.addStretch(1)
        rl.addWidget(holder)
        (wrapped if wrap else holders).append(holder)
        sv.addWidget(rw)
    panel_layout.addWidget(spec_block)
    width, = _align_columns((holders,), (field_w,))
    for holder in wrapped:
        holder.setFixedWidth(width)


def _make_label(
    text: str,
    size_px: float,
    color_hex: str,
    weight: int = 400,
    align: Qt.AlignmentFlag | None = None,
    *,
    label_type: type[QLabel] = QLabel,
) -> QLabel:
    lab = label_type(text)
    if "<" in text:
        lab.setTextFormat(Qt.TextFormat.RichText)
    if align is not None:
        lab.setAlignment(align)
    lab.setStyleSheet(
        f"color: {color_hex}; font-size: {size_px}px; font-weight: {weight}; "
        "background: transparent;"
    )
    _enable_tnum(lab)
    return lab


def _status_mark(kind: str, tokens: Mapping[str, Any], size: float = 6.5) -> QLabel:
    color = QColor(tokens[_STATUS_COLOR_KEY.get(kind, "tert")])
    side = int(size) + 2
    pixmap = QPixmap(side * 3, side * 3)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(3, 3)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    if kind == "warn":
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(side / 2, 1.0),
                    QPointF(side - 1.0, side - 1.4),
                    QPointF(1.0, side - 1.4),
                ]
            )
        )
    else:
        painter.drawEllipse(QPointF(side / 2, side / 2), size / 2, size / 2)
    painter.end()
    pixmap.setDevicePixelRatio(3)
    lab = QLabel()
    lab.setPixmap(pixmap)
    lab.setFixedSize(side, side)
    lab.setStyleSheet("background: transparent;")
    return lab


class _Hairline(QWidget):
    """Single-device-pixel horizontal or vertical divider."""

    def __init__(
        self,
        color_hex: str,
        *,
        vertical: bool = False,
        length: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._color = QColor(color_hex)
        self._vertical = vertical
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
        painter = QPainter(self)
        painter.setPen(QPen(self._color, 0.5))
        if self._vertical:
            painter.drawLine(QPointF(0.25, 0.0), QPointF(0.25, float(self.height())))
        else:
            painter.drawLine(QPointF(0.0, 0.25), QPointF(float(self.width()), 0.25))
        painter.end()


def _inset_hairline(color_hex: str, left: int = 16, right: int = 0) -> QWidget:
    wrap = QWidget()
    wrap.setStyleSheet("background: transparent;")
    lay = QHBoxLayout(wrap)
    lay.setContentsMargins(left, 0, right, 0)
    lay.setSpacing(0)
    lay.addWidget(_Hairline(color_hex))
    return wrap


class _CrispFrame(QFrame):
    """Rounded frame with a crisp 1-device-pixel border."""

    def __init__(
        self,
        *,
        radius: float,
        bg_hex: str,
        border_hex: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._radius = radius
        self._bg = QColor(bg_hex)
        self._border = QColor(border_hex)
        self.setStyleSheet("background: transparent; border: none;")

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        painter.setBrush(self._bg)
        painter.setPen(QPen(self._border, 0.5))
        painter.drawRoundedRect(rect, self._radius, self._radius)
        painter.end()


def _tag_chip(text: str, tokens: Mapping[str, Any], *, accent: bool = False) -> QFrame:
    bg = tokens["accent_soft"] if accent else tokens["sunken"]
    fg = tokens["accent_fg"] if accent else tokens["sub"]
    weight = 600 if accent else 500
    chip = _CrispFrame(radius=5.0, bg_hex=bg, border_hex=tokens["border"])
    chip.setFixedHeight(20)
    chip.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    lay = QHBoxLayout(chip)
    lay.setContentsMargins(6, 1, 6, 1)
    lay.setSpacing(0)
    lay.addWidget(_make_label(text, 10.5, fg, weight=weight))
    return chip


class MinimalDotTrack(QWidget):
    """Compact horizontal position track with a single dot marker.

    ``width`` is the preferred width. The track becomes narrower when its row needs the space for text.
    """

    def __init__(
        self,
        fraction: float,
        *,
        active: bool = False,
        width: int = 60,
        tokens: Mapping[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = dict(get_theme())
        if tokens is not None:
            self._tokens.update(tokens)
        self._fraction = max(0.0, min(1.0, float(fraction)))
        self._active = active
        self._width = width
        self.setFixedHeight(16)
        self.setMinimumWidth(min(width, _TRACK_MIN_WIDTH))
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(self._width, 16)

    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        """Update track and dot colors from Style P2 theme tokens."""
        self._tokens.update(tokens)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        cy = h / 2.0
        painter.setPen(QPen(QColor(self._tokens["border_strong"]), 0.75))
        painter.drawLine(QPointF(4.0, cy), QPointF(w - 4.0, cy))
        painter.setPen(Qt.PenStyle.NoPen)
        color = self._tokens["accent"] if self._active else self._tokens["tert"]
        painter.setBrush(QColor(color))
        cx = 4.0 + self._fraction * (w - 8.0)
        radius = 3.0 if self._active else 2.1
        painter.drawEllipse(QPointF(cx, cy), radius, radius)
        painter.end()


class _FrontRow(QFrame):
    """Clickable Pareto front row with dot track and hover highlight."""

    clicked = Signal(int)

    def __init__(
        self,
        item: FrontListItem,
        *,
        fraction: float,
        selected: bool,
        track_width: int,
        tokens: Mapping[str, Any],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._index = item.index
        self._selected = selected
        self._tokens = tokens
        self.setObjectName("frontRowSel" if selected else "frontRow")
        self.setFixedHeight(26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        if selected:
            self.setStyleSheet(
                f"QFrame#frontRowSel {{ background: {tokens['accent_soft']}; "
                "border: none; border-radius: 7px; }"
            )
        else:
            self.setStyleSheet(
                "QFrame#frontRow { background: transparent; border: none; border-radius: 7px; }"
                f"QFrame#frontRow:hover {{ background: {tokens['row_hover']}; }}"
            )

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 0, 6, 0)
        lay.setSpacing(6)

        id_lab = _make_label(
            f"#{item.index}",
            12.5,
            tokens["accent_fg"] if selected else tokens["fg"],
            weight=600 if selected else 400,
        )
        lay.addWidget(id_lab)

        lay.addWidget(
            MinimalDotTrack(fraction, active=selected, width=track_width, tokens=tokens)
        )
        lay.addStretch(1)

        primary_lab = _make_label(
            item.primary_text,
            12.5,
            tokens["fg"],
            weight=600 if selected else 400,
            align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        lay.addWidget(primary_lab)

        sec_color = tokens.get(item.secondary_tone, tokens["sub"])
        secondary_lab = _make_label(
            item.secondary_text,
            12.5,
            sec_color,
            weight=600 if selected else 400,
            align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        )
        lay.addWidget(secondary_lab)
        self.columns = (id_lab, primary_lab, secondary_lab)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._index)
            event.accept()
            return
        super().mousePressEvent(event)


def _band_header(
    title: str,
    tokens: Mapping[str, Any],
    *,
    first: bool = False,
    count: int | None = None,
    tag: str | None = None,
    right_text: str | None = None,
    actions: Sequence[tuple[str, str, bool, Callable[[], None]]] = (),
) -> QWidget:
    """Neutral section band header without colored side strips or underlines."""
    wrap = QWidget()
    wrap.setStyleSheet("background: transparent;")
    vl = QVBoxLayout(wrap)
    vl.setContentsMargins(0, 0, 0, 0)
    vl.setSpacing(0)

    if not first:
        vl.addWidget(_Hairline(tokens["border"]))

    bar = QFrame()
    bar.setObjectName("designBandBar")
    bar.setMinimumHeight(31)
    bar.setStyleSheet(f"QFrame#designBandBar {{ background: {tokens['sunken']}; border: none; }}")
    hl = QHBoxLayout(bar)
    hl.setContentsMargins(16, 4, 12, 4)
    hl.setSpacing(6)

    # The title wraps when the band is too narrow, and the band becomes taller.
    hl.addWidget(_make_label(title, 11.5, tokens["sub"], weight=600, label_type=_WrapLabel))
    if count is not None:
        hl.addWidget(_make_label(str(count), 11.5, tokens["tert"], weight=500))
    if tag:
        hl.addWidget(_tag_chip(tag, tokens, accent=True))
    hl.addStretch(1)

    if right_text:
        hl.addWidget(_make_label(right_text, 11.0, tokens["tert"], weight=500))

    for text, icon_name, enabled, callback in actions:
        btn = QPushButton(text)
        btn.setFixedHeight(20)
        btn.setEnabled(enabled)
        btn.setCursor(
            Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor
        )
        icon_color = tokens["accent_fg"] if enabled else tokens["tert"]
        btn.setIcon(_render_icon(icon_name, icon_color, size=13, stroke=1.75))
        btn.setIconSize(QSize(13, 13))
        btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {icon_color}; "
            "padding: 0 2px 0 4px; font-size: 12px; font-weight: 500; border-radius: 5px; }"
            f"QPushButton:hover {{ background: {tokens['hover']}; }}"
        )
        btn.clicked.connect(callback)
        hl.addWidget(btn)

    vl.addWidget(bar)
    vl.addWidget(_Hairline(tokens["border"]))
    return wrap


class DesignPeekCard(QWidget):
    """Floating bottom-left peek card for a selected Quick Design candidate."""

    details_requested = Signal(int)

    def __init__(
        self,
        data: PeekDesignData | None = None,
        *,
        shadow: bool = True,
        tokens: Mapping[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = dict(get_theme())
        if tokens is not None:
            self._tokens.update(tokens)
        self._data: PeekDesignData | None = data
        self._shadow = shadow

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._outer = QVBoxLayout(self)
        pad = 14 if shadow else 0
        self._outer.setContentsMargins(pad, pad, pad, pad)
        self._outer.setSpacing(0)

        self._rebuild()

    def set_design(self, data: PeekDesignData | None) -> None:
        """Update the displayed design summary, or hide when None."""
        self._data = data
        self.setVisible(data is not None)
        self._rebuild()

    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        """Apply Style P2 theme tokens and rebuild the peek card."""
        self._tokens.update(tokens)
        self._rebuild()

    def _clear_outer(self) -> None:
        while self._outer.count():
            item = self._outer.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def _rebuild(self) -> None:
        self._clear_outer()
        d = self._data
        if d is None:
            return
        t = self._tokens

        card = _CrispFrame(radius=10.0, bg_hex=t["popover"], border_hex=t["border"])
        lay = QHBoxLayout(card)
        lay.setContentsMargins(16, 10, 12, 10)
        lay.setSpacing(16)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(4)
        l_mm = val_unit(f"{d.l_mm:g}", "mm")
        t_mm = val_unit(f"{d.t_mm:g}", "mm")
        title_html = f"{d.topo} · {SYM['L']} {l_mm} · {SYM['t']} {t_mm}"
        title_col.addWidget(_make_label(title_html, 13.0, t["fg"], weight=600))

        if d.tags:
            tags_row = QHBoxLayout()
            tags_row.setContentsMargins(0, 0, 0, 0)
            tags_row.setSpacing(5)
            for tag in d.tags:
                tags_row.addWidget(_tag_chip(_TAG_LABELS.get(tag, tag), t, accent=False))
            tags_row.addStretch(1)
            title_col.addLayout(tags_row)
        lay.addLayout(title_col)

        lay.addWidget(_Hairline(t["border"], vertical=True, length=34))

        metrics = (
            (f"体积 {SYM['V']}", val_unit(f"{d.V_m3 * 1e3:.3f}", "L")),
            ("重量", val_unit(f"{d.weight_kg:.3f}", "kg")),
            (
                f"热 / 冷压损 {SYM['dP_rel']}",
                val_unit(f"{d.dP_hot_max * 100:.2f} / {d.dP_cold_max * 100:.2f}", "%"),
            ),
            (f"{SYM['Re']} 热 / 冷", f"{d.Re_hot_max:.0f} / {d.Re_cold_max:.0f}"),
        )
        for name, val in metrics:
            col = QVBoxLayout()
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(2)
            col.addWidget(_make_label(name, 11.0, t["tert"], weight=400))
            col.addWidget(_make_label(val, 13.0, t["fg"], weight=500))
            lay.addLayout(col)

        lay.addWidget(_Hairline(t["border"], vertical=True, length=34))

        validity_row = QHBoxLayout()
        validity_row.setContentsMargins(0, 0, 0, 0)
        validity_row.setSpacing(6)
        validity_row.addWidget(_status_mark(d.validity_kind, t, size=6.5))
        validity_row.addWidget(_make_label(d.validity_text, 12.0, t["fg"], weight=500))
        lay.addLayout(validity_row)

        detail_btn = QPushButton("详情")
        detail_btn.setFixedHeight(26)
        detail_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        detail_btn.setIcon(_render_icon("chevr", t["sub"], size=14, stroke=1.65))
        detail_btn.setIconSize(QSize(14, 14))
        detail_btn.setStyleSheet(
            f"QPushButton {{ background: {t['panel']}; border: 1px solid {t['border_strong']}; "
            f"border-radius: 6px; padding: 0 10px; font-size: 12px; color: {t['fg']}; }}"
            f"QPushButton:hover {{ background: {t['hover']}; }}"
        )
        detail_btn.clicked.connect(lambda _=False, idx=d.index: self.details_requested.emit(idx))
        lay.addWidget(detail_btn)

        if self._shadow:
            key_fx = QGraphicsDropShadowEffect(card)
            key_fx.setBlurRadius(7)
            key_fx.setOffset(0, 2)
            key_fx.setColor(QColor(*t["shadow_key"]))
            card.setGraphicsEffect(key_fx)

            amb_fx = QGraphicsDropShadowEffect(self)
            amb_fx.setBlurRadius(24)
            amb_fx.setOffset(0, 5)
            amb_fx.setColor(QColor(*t["shadow_ambient"]))
            self.setGraphicsEffect(amb_fx)

        self._outer.addWidget(card)
        self.adjustSize()


class SelectedDesignPanel(QWidget):
    """Selected-design drawer content for Optimization in Style P2.

    Displays two objective cells, key-value specification rows, a clickable
    dot-track front list, and the operating-condition grid. Contains no mini
    Pareto chart, no grey captions, and no colored side strips.
    """

    load_requested = Signal(int)
    export_requested = Signal(int)
    front_item_selected = Signal(int)

    def __init__(
        self,
        data: SelectedDesignData | None = None,
        *,
        compact: bool = False,
        tokens: Mapping[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = dict(get_theme())
        if tokens is not None:
            self._tokens.update(tokens)
        self._compact = compact
        self._data: SelectedDesignData | None = data

        self.setStyleSheet("background: transparent;")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        self._rebuild()

    def set_data(self, data: SelectedDesignData | None) -> None:
        """Replace the selected design snapshot and rebuild the drawer body."""
        self._data = data
        self._rebuild()

    def set_compact(self, compact: bool) -> None:
        """Switch column and dot-track widths for narrow viewports."""
        if self._compact == compact:
            return
        self._compact = compact
        self._rebuild()

    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        """Apply Style P2 theme tokens and rebuild."""
        self._tokens.update(tokens)
        self._rebuild()

    def _clear_layout(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def _rebuild(self) -> None:
        self._clear_layout()
        d = self._data
        t = self._tokens

        if d is None:
            empty = QWidget()
            empty.setStyleSheet("background: transparent;")
            el = QVBoxLayout(empty)
            el.setContentsMargins(16, 28, 16, 28)
            el.addWidget(
                _make_label(
                    "尚未选择方案",
                    12.5,
                    t["sub"],
                    align=Qt.AlignmentFlag.AlignCenter,
                )
            )
            self._layout.addWidget(empty)
            return

        # 1. Header band with Load and Export actions.
        self._layout.addWidget(
            _band_header(
                f"方案 #{d.index}",
                t,
                first=True,
                tag=d.tag or None,
                actions=(
                    (
                        "载入",
                        "upload",
                        d.can_load,
                        lambda _=False, idx=d.index: self.load_requested.emit(idx),
                    ),
                    (
                        "导出坐标",
                        "download",
                        d.can_export,
                        lambda _=False, idx=d.index: self.export_requested.emit(idx),
                    ),
                ),
            )
        )

        # 2. Two objective cells side by side.
        obj_bar = QWidget()
        obj_bar.setStyleSheet("background: transparent;")
        obj_bar.setFixedHeight(52)
        ol = QHBoxLayout(obj_bar)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(0)
        for pos, cell in enumerate(d.objectives):
            if pos:
                ol.addWidget(_Hairline(t["border"], vertical=True))
            col = QWidget()
            col.setStyleSheet("background: transparent;")
            cl = QVBoxLayout(col)
            cl.setContentsMargins(16, 6, 12, 6)
            cl.setSpacing(1)
            cl.addWidget(_make_label(cell.label, 11.0, t["sub"], weight=400))
            val_color = t.get(cell.tone, t["fg"])
            cl.addWidget(_make_label(cell.value, 15.0, val_color, weight=600))
            ol.addWidget(col, 1)
        self._layout.addWidget(obj_bar)
        self._layout.addWidget(_Hairline(t["border"]))

        # 3. Specification rows under Alignment Rule A.
        field_w = _FIELD_WIDTH_COMPACT if self._compact else _FIELD_WIDTH_DESKTOP
        if d.spec_rows:
            _add_spec_rows(self._layout, d.spec_rows, field_w, t)

        # 4. Dot-track front list.
        if d.front_items:
            self._layout.addWidget(
                _band_header(
                    d.front_title,
                    t,
                    count=len(d.front_items),
                    right_text=d.front_sort_label,
                )
            )
            values = [item.primary_value for item in d.front_items]
            v_lo, v_hi = min(values), max(values)
            span = max(1e-9, v_hi - v_lo)
            track_w = 42 if self._compact else 60

            fwrap = QWidget()
            fwrap.setStyleSheet("background: transparent;")
            fl = QVBoxLayout(fwrap)
            fl.setContentsMargins(8, 6, 8, 8)
            fl.setSpacing(0)
            items = list(d.front_items)
            rows: list[_FrontRow] = []
            for pos, item in enumerate(items):
                selected = item.index == d.index
                frac = 0.5 if v_hi == v_lo else (item.primary_value - v_lo) / span
                row_widget = _FrontRow(
                    item,
                    fraction=frac,
                    selected=selected,
                    track_width=track_w,
                    tokens=t,
                )
                row_widget.clicked.connect(self.front_item_selected.emit)
                rows.append(row_widget)
                fl.addWidget(row_widget)
                if (
                    pos < len(items) - 1
                    and not selected
                    and items[pos + 1].index != d.index
                ):
                    fl.addWidget(_inset_hairline(t["border"], left=8, right=8))
            self._layout.addWidget(fwrap)
            _align_columns(tuple(zip(*(row.columns for row in rows))), _FRONT_COLUMN_WIDTHS)

        # 5. Condition grid with locked mass-flow header and objective wording.
        if d.conditions:
            n_cond = len(d.conditions)
            obj_text = format_objective_summary(
                n_cond, d.objective_mode, imported=d.imported_conditions
            )
            self._layout.addWidget(
                _band_header(
                    "工况",
                    t,
                    count=n_cond,
                    right_text=f"目标：{obj_text}",
                )
            )
            cwrap = QWidget()
            cwrap.setStyleSheet("background: transparent;")
            cw = QVBoxLayout(cwrap)
            cw.setContentsMargins(16, 8, 16, 12)
            cw.setSpacing(0)

            cgrid = _CrispFrame(radius=8.0, bg_hex=t["canvas"], border_hex=t["border"])
            cgv = QVBoxLayout(cgrid)
            cgv.setContentsMargins(1, 1, 1, 1)
            cgv.setSpacing(0)

            gh = QFrame()
            gh.setStyleSheet(
                f"background: {t['sunken']}; border: none; "
                "border-top-left-radius: 7px; border-top-right-radius: 7px;"
            )
            gh.setMinimumHeight(25)
            ghl = QHBoxLayout(gh)
            ghl.setContentsMargins(10, 0, 10, 0)
            flow_label = _make_label(
                f"质量流量 {SYM['m_A']} / {SYM['m_B']} [kg/s]", 11.0, t["sub"], weight=500
            )
            flow_label.setWordWrap(True)
            ghl.addWidget(flow_label, 1)
            if d.objective_mode in ("mass", "mass_requirements"):
                share_text = "逐项约束"
            elif n_cond > 1:
                share_text = f"各占 1/{n_cond}"
            else:
                share_text = ""
            if share_text:
                ghl.addWidget(_make_label(share_text, 11.0, t["tert"], weight=500))
            cgv.addWidget(gh)

            conds = list(d.conditions)
            cols = 1 if n_cond == 1 or any(c.detail_text for c in conds) else 2
            for start in range(0, n_cond, cols):
                cgv.addWidget(_Hairline(t["border"]))
                rw = QWidget()
                rw.setStyleSheet("background: transparent;")
                rw.setMinimumHeight(42)
                rl = QHBoxLayout(rw)
                rl.setContentsMargins(0, 0, 0, 0)
                rl.setSpacing(0)
                for col_i in range(cols):
                    if col_i:
                        rl.addWidget(_Hairline(t["border"], vertical=True))
                    idx = start + col_i
                    cell = QWidget()
                    cell.setStyleSheet("background: transparent;")
                    cl = QVBoxLayout(cell)
                    cl.setContentsMargins(10, 4, 10, 4)
                    cl.setSpacing(1)
                    if idx < n_cond:
                        c = conds[idx]
                        name = _make_label(c.condition_id, 12.0, t["fg"], weight=600, label_type=_ConditionName)
                        name.setTextFormat(Qt.TextFormat.PlainText)
                        name.setWordWrap(True)
                        name.setToolTip(c.condition_id)
                        name.setAccessibleName(c.condition_id)
                        cl.addWidget(name)
                        detail = c.detail_text
                        if not detail:
                            ma = "—" if c.mass_flow_a_kg_s is None else f"{c.mass_flow_a_kg_s:.4f}"
                            mb = "—" if c.mass_flow_b_kg_s is None else f"{c.mass_flow_b_kg_s:.4f}"
                            detail = f"A {ma} · B {mb}"
                        detail_label = _make_label(detail, 11.0, t["tert"], weight=400)
                        detail_label.setTextFormat(Qt.TextFormat.PlainText)
                        detail_label.setWordWrap(True)
                        cl.addWidget(detail_label)
                    rl.addWidget(cell, 1)
                cgv.addWidget(rw)

            cw.addWidget(cgrid)
            self._layout.addWidget(cwrap)


class QuickVerificationPanel(QWidget):
    """Show the shortlist controls and the selected condition from its verification record."""

    options_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        from tm1.applications.design.verify_3d import DEFAULT_TOP_K

        self.entry = None
        self.verification = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        self.title = QLabel("三维复核")
        self.title.setWordWrap(True)
        self.title.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.title)
        form = QFormLayout()
        self.count = QSpinBox()
        self.count.setRange(1, DEFAULT_TOP_K)
        self.count.setValue(DEFAULT_TOP_K)
        form.addRow("按体积取前几项", self.count)
        self.ports = QComboBox()
        self.ports.addItem("全开口", "full_open")
        self.ports.addItem("上海错列", "shanghai_staggered")
        form.addRow("端口", self.ports)
        self._df_mode = "cfd_smooth"
        self.drag = QLabel("CFD 光滑壁面")
        self.drag.setWordWrap(True)
        self.drag.setToolTip("三维复核沿用本次初筛的实际阻力口径；如需更改，请在“输入”页修改阻力模型并重新初筛。")
        form.addRow("阻力模型", self.drag)
        layout.addLayout(form)
        self.fine = QCheckBox("细网终验")
        self.fine.setChecked(True)
        self.verify = QPushButton("一键 3D 复核")
        actions = QHBoxLayout()
        actions.addWidget(self.fine)
        actions.addWidget(self.verify, 1)
        layout.addLayout(actions)
        for signal in (self.count.valueChanged, self.ports.currentIndexChanged,
                       self.fine.toggled):
            signal.connect(lambda _value: self.options_changed.emit())

        self.label = QLabel()
        self.label.setWordWrap(True)
        layout.addWidget(self.label)
        self.details = QLabel()
        self.details.setTextFormat(Qt.TextFormat.PlainText)
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        self.condition = QComboBox()
        self.condition.currentIndexChanged.connect(self._show_condition)
        layout.addWidget(self.condition)
        self.comparison = QWidget()
        table = QGridLayout(self.comparison)
        table.setContentsMargins(0, 0, 0, 0)
        table.setHorizontalSpacing(4)
        headers = ("指标", "快算", "3D 粗网", "3D 细网", "余量 %")
        for col, caption in enumerate(headers):
            table.addWidget(QLabel(caption), 0, col)
        self.cells = []
        for row, metric in enumerate(("热 Q [kW]", "热压损 [%]", "冷压损 [%]", "热出口 [K]", "冷出口 [K]"), 1):
            table.addWidget(QLabel(metric), row, 0)
            values = [QLabel() for _ in range(4)]
            for col, value in enumerate(values, 1):
                value.setAlignment(Qt.AlignmentFlag.AlignRight)
                table.addWidget(value, row, col)
            self.cells.append(values)
        self.comparison.setToolTip("余量为细网相对约束余量，正数表示有余量。")
        layout.addWidget(self.comparison)
        self.condition_detail = QLabel()
        self.condition_detail.setWordWrap(True)
        self.condition_detail.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.condition_detail)
        self.load = QPushButton("载入到三维算例")
        layout.addWidget(self.load)
        self.accuracy = QLabel()
        self.accuracy.setWordWrap(True)
        layout.addWidget(self.accuracy)
        self.set_result(None, None)

    def set_screening_drag_mode(self, df_mode: str, *, note: str = "") -> None:
        self._df_mode = "experimental" if df_mode == "experimental" else "cfd_smooth"
        label = "实验标定" if self._df_mode == "experimental" else "CFD 光滑壁面"
        self.drag.setText(f"{label}（{note}）" if note else label)

    def options(self):
        return dict(top_k=self.count.value(), port_template=self.ports.currentData(),
                    df_mode=self._df_mode, fine_check=self.fine.isChecked(),
                    allow_low_re_corners=True)

    def set_result(self, verification, entry):
        self.verification = verification
        self.entry = entry
        self.condition.blockSignals(True)
        self.condition.clear()
        self.label.setText("" if self.fine.isChecked() else "待核")
        self.details.clear()
        self.accuracy.clear()
        if verification:
            notes = verification["accuracy_statement"]
            self.accuracy.setText("\n".join(notes[key]["note_zh"] for key in
                                            ("air_side", "water_side", "core_and_transfer_scope")))
            track = verification["recommendation_track"]
            recommended = verification["recommended"]
            is_winner = bool(entry and recommended and entry["rank_3d"] == recommended["rank_3d"])
            detail = []
            if entry is None:
                caption = "未进入本次复核范围"
            elif not verification["policy"]["fine_check"]:
                caption = "待核"
            elif is_winner:
                caption = verification["recommendation_label_zh"]
                if track == "exploration":
                    names = {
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
                    used = recommended["exceptions_used"]
                    detail.append("采用的研究例外：" + "、".join(names.get(key, key) for key in used))
                    if "low_re_corners" in used:
                        shares = recommended["low_re_heat_share_max"]
                        parts = []
                        for side, name in (("A", "热侧 A"), ("B", "冷侧 B")):
                            share = shares[side]
                            amount = "无数据" if share is None else f"{share:.2%}"
                            parts.append(f"{name} {amount}")
                        detail.append("各工况最大低 Re 热量占比：" + "，".join(parts))
            elif entry["fine_check_status"] == "flipped":
                caption = "细网终验未通过"
            elif not entry["coarse_summary"]["constraints_passed"]:
                caption = "粗网约束未通过"
            elif entry["coarse_summary"]["unapproved_rejects"]:
                caption = "未通过复核资格"
            else:
                caption = "未获终验推荐"
            if entry:
                detail.extend(entry["fine_flip_reasons"])
                detail.extend(entry["coarse_summary"]["unapproved_rejects"])
                for condition in entry["coarse_conditions"]:
                    self.condition.addItem(f"工况 {condition['case']}", condition["case"])
            self.label.setText(caption)
            theme = get_theme()
            color = theme["warn"] if is_winner and track == "exploration" else theme["fg"]
            weight = 800 if is_winner and track == "exploration" else 600
            self.label.setStyleSheet(f"color: {color}; font-weight: {weight};")
            self.details.setText("\n".join(dict.fromkeys(detail)))
        else:
            self.label.setStyleSheet("")
        self.details.setVisible(bool(self.details.text()))
        self.condition.blockSignals(False)
        self.condition.setVisible(entry is not None)
        self.comparison.setVisible(entry is not None)
        self.accuracy.setVisible(bool(verification))
        self.load.setVisible(entry is not None)
        self._show_condition()

    def condition_rows(self):
        case = self.condition.currentData()
        if self.entry is None:
            return {}, {}, {}
        def matching(rows):
            return next((row for row in rows if row["case"] == case), {})
        return (matching(self.entry["approx"]["percase"]), matching(self.entry["coarse_conditions"]),
                matching(self.entry["fine_conditions"]))

    def _show_condition(self):
        approx, coarse, fine = self.condition_rows()
        selected = fine or coarse
        reasons = [selected.get("reason"), *((selected.get("constraints") or {}).get("violations") or ())]
        self.condition_detail.setText("\n".join(reason for reason in reasons if reason))
        self.condition_detail.setVisible(bool(self.condition_detail.text()))
        self.load.setEnabled(bool(selected.get("artifacts")))
        self.load.setToolTip("载入所选工况的" + ("细网" if fine else "粗网") + "输入与场图")
        constraints = fine.get("constraints") or {}
        thermal = constraints.get("thermal") or {}
        metrics = (
            ("Q_W", "Q_hot_W", .001, thermal if thermal.get("kind") == "duty" else {}),
            ("dP_hot_frac", "dP_hot_frac", 100, constraints.get("dP_hot") or {}),
            ("dP_cold_frac", "dP_cold_frac", 100, constraints.get("dP_cold") or {}),
            ("T_out_hot_K", "T_out_hot_K", 1, thermal if thermal.get("kind") == "outlet_temperature" else {}),
            ("T_out_cold_K", "T_out_cold_K", 1, {}),
        )
        for cells, (quick_key, key, scale, margin) in zip(self.cells, metrics):
            values = (approx.get(quick_key), (coarse.get("metrics") or {}).get(key),
                      (fine.get("metrics") or {}).get(key))
            precision = ".2f" if key in ("T_out_hot_K", "T_out_cold_K") else ".3g"
            for cell, value in zip(cells[:3], values):
                cell.setText(format(value * scale, precision) if isinstance(value, (float, int)) else "—")
            margin_norm = margin.get("margin_norm")
            cells[3].setText(f"{100 * margin_norm:.3g}" if isinstance(margin_norm, (float, int)) else "—")


class SelectedQuickDesignPanel(QWidget):
    """Selected-design drawer content for Quick Design in Style P2."""

    def __init__(
        self,
        data: SelectedQuickDesignData | None = None,
        *,
        compact: bool = False,
        tokens: Mapping[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = dict(get_theme())
        if tokens is not None:
            self._tokens.update(tokens)
        self._compact = compact
        self._data: SelectedQuickDesignData | None = data

        self.setStyleSheet("background: transparent;")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self._rebuild()

    def set_data(self, data: SelectedQuickDesignData | None) -> None:
        """Replace the selected Quick Design snapshot and rebuild."""
        self._data = data
        self._rebuild()

    def set_compact(self, compact: bool) -> None:
        """Adjust value column width for compact viewports."""
        if self._compact == compact:
            return
        self._compact = compact
        self._rebuild()

    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        """Apply Style P2 theme tokens and rebuild."""
        self._tokens.update(tokens)
        self._rebuild()

    def _clear_layout(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def _rebuild(self) -> None:
        self._clear_layout()
        d = self._data
        t = self._tokens

        if d is None:
            empty = QWidget()
            empty.setStyleSheet("background: transparent;")
            el = QVBoxLayout(empty)
            el.setContentsMargins(16, 28, 16, 28)
            el.addWidget(
                _make_label(
                    "尚未选择可行设计",
                    12.5,
                    t["sub"],
                    align=Qt.AlignmentFlag.AlignCenter,
                )
            )
            self._layout.addWidget(empty)
            return

        first_tag = _TAG_LABELS.get(d.tags[0], d.tags[0]) if d.tags else None
        self._layout.addWidget(_band_header(d.title_html, t, first=True, tag=first_tag))

        obj_bar = QWidget()
        obj_bar.setStyleSheet("background: transparent;")
        obj_bar.setFixedHeight(52)
        ol = QHBoxLayout(obj_bar)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(0)
        for pos, cell in enumerate(d.objectives):
            if pos:
                ol.addWidget(_Hairline(t["border"], vertical=True))
            col = QWidget()
            col.setStyleSheet("background: transparent;")
            cl = QVBoxLayout(col)
            cl.setContentsMargins(16, 6, 12, 6)
            cl.setSpacing(1)
            cl.addWidget(_make_label(cell.label, 11.0, t["sub"], weight=400))
            val_color = t.get(cell.tone, t["fg"])
            cl.addWidget(_make_label(cell.value, 15.0, val_color, weight=600))
            ol.addWidget(col, 1)
        self._layout.addWidget(obj_bar)
        self._layout.addWidget(_Hairline(t["border"]))

        field_w = _FIELD_WIDTH_COMPACT if self._compact else _FIELD_WIDTH_DESKTOP
        if d.spec_rows:
            _add_spec_rows(self._layout, d.spec_rows, field_w, t)

        if d.case_rows:
            self._layout.addWidget(_band_header("逐工况记录", t, count=len(d.case_rows)))
            cblock = QWidget()
            cblock.setStyleSheet("background: transparent;")
            cv = QVBoxLayout(cblock)
            cv.setContentsMargins(0, 0, 0, 8)
            cv.setSpacing(0)
            for idx, (cid, summary) in enumerate(d.case_rows):
                if idx:
                    cv.addWidget(_inset_hairline(t["border"], left=16, right=0))
                rw = QWidget()
                rw.setStyleSheet("background: transparent;")
                rl = QVBoxLayout(rw)
                rl.setContentsMargins(16, 6, 16, 6)
                rl.setSpacing(2)
                rl.addWidget(_make_label(cid, 12.0, t["fg"], weight=600))
                rl.addWidget(_make_label(summary, 11.0, t["sub"], weight=400))
                cv.addWidget(rw)
            self._layout.addWidget(cblock)


__all__ = [
    "ConditionCell",
    "DesignPeekCard",
    "FrontListItem",
    "MinimalDotTrack",
    "ObjectiveCell",
    "PeekDesignData",
    "SelectedDesignData",
    "SelectedDesignPanel",
    "SelectedQuickDesignData",
    "SelectedQuickDesignPanel",
    "SpecRow",
    "format_objective_summary",
]
