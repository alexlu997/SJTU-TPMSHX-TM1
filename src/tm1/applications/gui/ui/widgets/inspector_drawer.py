from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy,
    QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

from tm1.applications.gui.ui.widgets.field_factory import _enable_tnum
from tm1.applications.gui.ui.widgets.nav_rail import _Hairline, _box, _clear_layout, _paint_rounded_card, _render_svg_icon
from tm1.applications.gui.ui.theme.theme import get_theme, seg_styles

DRAWER_WIDTH, DRAWER_WIDTH_COMPACT = 376, 340
_ICON_PATHS = {
    "x": '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
    "chevd": '<path d="m6 9 6 6 6-6"/>',
    "chevr": '<path d="m9 18 6-6-6-6"/>',
}

def _render_icon(name: str, color: str, size: int = 14, stroke: float = 1.65):
    return _render_svg_icon(_ICON_PATHS[name], color, size, stroke)

class _TagChip(QFrame):
    def __init__(self, text: str, tokens: Mapping[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tokens = dict(tokens)
        self.setFixedHeight(20); self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self._label = QLabel(text)
        _box(QHBoxLayout, self, (6, 1, 6, 1)).addWidget(self._label)
        self.apply_theme(tokens)

    def set_text(self, text: str) -> None: self._label.setText(text)
    def paintEvent(self, event) -> None: _paint_rounded_card(self, self._tokens["accent_soft"], self._tokens["border"], 5.0)

    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens)
        self._label.setStyleSheet(f"color: {self._tokens['accent_fg']}; font-size: 10.5px; font-weight: 600; background: transparent;")
        self.update()

class DrawerTabStrip(QFrame):
    current_changed = Signal(int)

    def __init__(
        self, labels: Sequence[str] = (), current_index: int = 0,
        tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = {**get_theme(), **(tokens or {})}
        self._labels: list[str] = []; self._badges: dict[int, int] = {}; self._buttons: list[QPushButton] = []
        self._current_index = 0
        self.setObjectName("drawerTabStrip")
        self._layout = _box(QHBoxLayout, self, (2, 2, 2, 2), 2)
        self.set_tabs(labels, current_index=current_index)

    def set_tabs(self, labels: Sequence[str], current_index: int = 0) -> None:
        _clear_layout(self._layout)
        self._labels, self._buttons = list(labels), []
        for idx, text in enumerate(self._labels):
            btn = QPushButton(text); btn.setFixedHeight(24); btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, i=idx: self._on_tab_clicked(i))
            self._buttons.append(btn); self._layout.addWidget(btn)
        self._current_index = max(0, min(current_index, len(self._labels) - 1)) if self._labels else -1
        self._refresh()

    def current_index(self) -> int: return self._current_index
    def apply_theme(self, tokens: Mapping[str, Any]) -> None: self._tokens.update(tokens); self._refresh()

    def set_current_index(self, index: int) -> None:
        if self._buttons and (clamped := max(0, min(index, len(self._buttons) - 1))) != self._current_index:
            self._current_index = clamped; self._refresh()

    def set_tab_badge(self, index: int, count: int) -> None:
        if 0 <= index < len(self._buttons):
            n = self._badges[index] = max(0, int(count))
            base = self._labels[index]
            self._buttons[index].setText(f"{base} ⚠{n}" if n > 0 else base)

    def _on_tab_clicked(self, index: int) -> None:
        if index != self._current_index:
            self._current_index = index; self._refresh(); self.current_changed.emit(index)

    def _refresh(self) -> None:
        shell, on, off = seg_styles(self._tokens, pad="0 9px", selector="QFrame#drawerTabStrip")
        self.setStyleSheet(shell)
        for idx, btn in enumerate(self._buttons):
            btn.setStyleSheet(on if idx == self._current_index else off)

class BandHeader(QWidget):
    clicked = Signal()

    def __init__(
        self, title: str, *, first: bool = False, collapsible: bool = False, expanded: bool = True,
        count: int | None = None, tag: str | None = None, right_widget: QWidget | None = None,
        actions: Sequence[tuple[str, Callable[[], None]]] = (), tokens: Mapping[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = {**get_theme(), **(tokens or {})}
        self._collapsible, self._expanded, self._badge_count = collapsible, expanded, 0
        outer = _box(QVBoxLayout, self)
        self._top_line = None if first else _Hairline(self._tokens)
        if self._top_line is not None: outer.addWidget(self._top_line)

        self._bar = QFrame(); self._bar.setObjectName("bandHeaderBar"); self._bar.setFixedHeight(31)
        if collapsible:
            self._bar.setCursor(Qt.CursorShape.PointingHandCursor); self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        row = _box(QHBoxLayout, self._bar, (14 if collapsible else 16, 0, 12, 0), 6)

        self._chevron: QLabel | None = None
        if collapsible:
            self._chevron = QLabel(); self._chevron.setFixedSize(12, 12); self._chevron.setStyleSheet("background: transparent;")
            row.addWidget(self._chevron)
        self._title_label = QLabel(title)
        if "<" in title: self._title_label.setTextFormat(Qt.TextFormat.RichText)
        row.addWidget(self._title_label)

        self._count_label = QLabel("" if count is None else str(count)); _enable_tnum(self._count_label)
        self._count_label.setVisible(count is not None); row.addWidget(self._count_label)
        self._badge_label = QLabel(); _enable_tnum(self._badge_label); self._badge_label.hide(); row.addWidget(self._badge_label)
        self._tag_chip = _TagChip(tag, self._tokens) if tag else None
        if self._tag_chip is not None: row.addWidget(self._tag_chip)

        row.addStretch(1)
        self._right_slot = _box(QHBoxLayout, spacing=6); row.addLayout(self._right_slot)
        self._right_widget: QWidget | None = None
        if right_widget is not None: self.set_right_widget(right_widget)

        self._action_buttons: list[QPushButton] = []
        for label_text, callback in actions:
            btn = QPushButton(label_text); btn.setFixedHeight(20); btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(callback); self._action_buttons.append(btn); row.addWidget(btn)

        outer.addWidget(self._bar)
        self._bottom_line = _Hairline(self._tokens); outer.addWidget(self._bottom_line)
        self._refresh()

    def mousePressEvent(self, event) -> None:
        if self._collapsible and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(); event.accept(); return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        if self._collapsible and event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clicked.emit(); event.accept(); return
        super().keyPressEvent(event)

    def set_title(self, title: str) -> None: self._title_label.setText(title)
    def set_expanded(self, expanded: bool) -> None: self._expanded = expanded; self._refresh()
    def apply_theme(self, tokens: Mapping[str, Any]) -> None: self._tokens.update(tokens); self._refresh()

    def set_count(self, count: int | None) -> None:
        self._count_label.setVisible(count is not None)
        if count is not None: self._count_label.setText(str(count))

    def set_badge_count(self, count: int) -> None:
        self._badge_count = max(0, int(count))
        self._badge_label.setVisible(self._badge_count > 0)
        if self._badge_count > 0: self._badge_label.setText(f"⚠ {self._badge_count}")

    def set_right_widget(self, widget: QWidget | None) -> None:
        if self._right_widget is not None:
            self._right_slot.removeWidget(self._right_widget); self._right_widget.setParent(None)
        self._right_widget = widget
        if widget is not None: self._right_slot.addWidget(widget)

    def _refresh(self) -> None:
        t = self._tokens
        if self._top_line is not None: self._top_line.set_color(t["border"])
        self._bottom_line.set_color(t["border"])
        self._bar.setStyleSheet(f"QFrame#bandHeaderBar {{ background: {t['sunken']}; border: none; }}")
        self._title_label.setStyleSheet(f"color: {t['sub']}; font-size: 12px; font-weight: 600; background: transparent;")
        self._count_label.setStyleSheet(f"color: {t['tert']}; font-size: 12px; font-weight: 500; background: transparent;")
        self._badge_label.setStyleSheet(f"color: {t['warn']}; background: {t['warn_soft']}; border-radius: 5px; padding: 1px 6px; font-size: 11px; font-weight: 600;")
        if self._chevron is not None:
            self._chevron.setPixmap(_render_icon("chevd" if self._expanded else "chevr", t["tert"], 12).pixmap(QSize(12, 12)))
        if self._tag_chip is not None: self._tag_chip.apply_theme(t)
        action_qss = (
            f"QPushButton {{ background: transparent; border: none; color: {t['accent_fg']}; padding: 0 2px 0 4px; "
            f"font-size: 12px; font-weight: 500; border-radius: 5px; }}QPushButton:hover {{ background: {t['hover']}; }}"
        )
        for btn in self._action_buttons: btn.setStyleSheet(action_qss)

class CollapsibleBand(QWidget):
    toggled = Signal(bool)

    def __init__(
        self, title: str, *, first: bool = False, collapsible: bool = True, expanded: bool = True,
        count: int | None = None, tag: str | None = None, right_widget: QWidget | None = None,
        actions: Sequence[tuple[str, Callable[[], None]]] = (), tokens: Mapping[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._expanded = expanded
        layout = _box(QVBoxLayout, self)
        self.header = BandHeader(
            title, first=first, collapsible=collapsible, expanded=expanded, count=count,
            tag=tag, right_widget=right_widget, actions=actions, tokens=tokens,
        )
        if collapsible: self.header.clicked.connect(self.toggle)
        layout.addWidget(self.header)
        self._body = QWidget(); self._body.setObjectName("bandBody")
        self._body.setStyleSheet("QWidget#bandBody { background: transparent; }")
        self._body_layout = _box(QVBoxLayout, self._body); self._body.setVisible(expanded)
        layout.addWidget(self._body)

    def body_layout(self) -> QVBoxLayout: return self._body_layout
    def set_body(self, widget: QWidget) -> None: _clear_layout(self._body_layout); self._body_layout.addWidget(widget)
    def is_expanded(self) -> bool: return self._expanded
    def set_title(self, title: str) -> None: self.header.set_title(title)
    def toggle(self) -> None: self.set_expanded(not self._expanded)
    def set_badge_count(self, count: int) -> None: self.header.set_badge_count(count)
    def apply_theme(self, tokens: Mapping[str, Any]) -> None: self.header.apply_theme(tokens)

    def set_expanded(self, expanded: bool) -> None:
        if self._expanded != expanded:
            self._expanded = expanded; self._body.setVisible(expanded); self.header.set_expanded(expanded); self.toggled.emit(expanded)

class InspectorDrawer(QFrame):
    tab_changed = Signal(int)
    close_requested = Signal()
    open_changed = Signal(bool)

    def __init__(
        self, tabs: Sequence[tuple[str, QWidget]] = (), current_index: int = 0, *,
        opened: bool = True, compact: bool = False, tokens: Mapping[str, Any] | None = None, parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._tokens: dict[str, Any] = {**get_theme(), **(tokens or {})}
        self._opened, self._compact = opened, compact
        self._tab_titles: list[str] = []; self._tab_stack_map: list[int] = []
        self.setObjectName("inspectorDrawer"); self.setFixedWidth(DRAWER_WIDTH_COMPACT if compact else DRAWER_WIDTH)

        layout = _box(QVBoxLayout, self, (1, 1, 1, 1))
        head = _box(QHBoxLayout, margins=(16, 8, 10, 8), spacing=8)
        self.tab_strip = DrawerTabStrip(tokens=self._tokens)
        self.tab_strip.current_changed.connect(self._on_tab_changed)
        head.addWidget(self.tab_strip); head.addStretch(1)

        self.close_button = QToolButton(); self.close_button.setFixedSize(26, 26); self.close_button.setIconSize(QSize(15, 15))
        self.close_button.setToolTip("收起检查器  Ctrl+]"); self.close_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_button.clicked.connect(self.close_requested.emit)
        head.addWidget(self.close_button); layout.addLayout(head)

        self._head_line = _Hairline(self._tokens); layout.addWidget(self._head_line)
        self._stack = QStackedWidget(); self._stack.setObjectName("inspectorStack")
        self._stack.setStyleSheet("QStackedWidget#inspectorStack { background: transparent; border: none; }")
        layout.addWidget(self._stack, 1)
        self.set_tabs(tabs, current_index=current_index); self.setVisible(opened); self._refresh()

    def _wrap_scroll(self, content: QWidget) -> QScrollArea:
        scroll = QScrollArea(); scroll.setObjectName("inspectorScroll")
        scroll.setWidgetResizable(True); scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setObjectName("inspectorViewport")
        holder = QWidget(); holder.setObjectName("inspectorBodyHolder")
        inner = _box(QVBoxLayout, holder); inner.addWidget(content); inner.addStretch(1)
        scroll.setWidget(holder)
        return scroll

    def set_tabs(self, tabs: Sequence[tuple[str, QWidget]], current_index: int = 0) -> None:
        self.clear_tabs()
        for title, widget in tabs:
            self._tab_titles.append(title); self._stack.addWidget(self._wrap_scroll(widget))
        self._tab_stack_map = list(range(len(self._tab_titles)))
        self.tab_strip.set_tabs(self._tab_titles, current_index=current_index)
        if self._tab_titles:
            self._stack.setCurrentIndex(max(0, min(current_index, len(self._tab_titles) - 1)))
        self._refresh_scrollbars()

    def set_strip_entries(self, entries: Sequence[tuple[str, int]], active_strip_index: int = 0) -> None:
        labels = [label for label, _ in entries]
        self._tab_stack_map = [idx for _, idx in entries]
        clamped = max(0, min(active_strip_index, len(labels) - 1)) if labels else 0
        self.tab_strip.set_tabs(labels, current_index=clamped)
        if self._tab_stack_map: self._stack.setCurrentIndex(self._tab_stack_map[clamped])

    def set_stack_index(self, stack_index: int) -> None:
        if 0 <= stack_index < self._stack.count(): self._stack.setCurrentIndex(stack_index)
    def strip_index(self) -> int: return self.tab_strip.current_index()
    def current_index(self) -> int: return self._stack.currentIndex()
    def is_open(self) -> bool: return self._opened
    def set_compact(self, compact: bool) -> None: self._compact = compact; self.setFixedWidth(DRAWER_WIDTH_COMPACT if compact else DRAWER_WIDTH)
    def paintEvent(self, event) -> None: _paint_rounded_card(self, self._tokens["panel"], self._tokens["border"], 12.0)

    def add_tab(self, title: str, content: QWidget) -> int:
        self._tab_titles.append(title)
        idx = self._stack.addWidget(self._wrap_scroll(content))
        self.tab_strip.set_tabs(self._tab_titles, current_index=max(0, self.tab_strip.current_index()))
        self._refresh_scrollbars()
        return idx

    def clear_tabs(self) -> None:
        self._tab_titles.clear()
        while self._stack.count():
            w = self._stack.widget(0); self._stack.removeWidget(w); w.hide(); w.setParent(None); w.deleteLater()
        self.tab_strip.set_tabs(())

    def set_current_index(self, index: int) -> None:
        if not self._tab_titles: return
        clamped = max(0, min(index, self._stack.count() - 1))
        self._stack.setCurrentIndex(clamped)
        if clamped in self._tab_stack_map: self.tab_strip.set_current_index(self._tab_stack_map.index(clamped))

    def set_open(self, opened: bool) -> None:
        if self._opened != opened:
            self._opened = opened; self.setVisible(opened); self.open_changed.emit(opened)

    def apply_theme(self, tokens: Mapping[str, Any]) -> None:
        self._tokens.update(tokens); self.tab_strip.apply_theme(self._tokens)
        for child in (*self.findChildren(CollapsibleBand), *self.findChildren(BandHeader)):
            child.apply_theme(self._tokens)
        self._refresh()

    def _on_tab_changed(self, strip_idx: int) -> None:
        if 0 <= strip_idx < len(self._tab_stack_map): self._stack.setCurrentIndex(self._tab_stack_map[strip_idx])
        elif 0 <= strip_idx < self._stack.count(): self._stack.setCurrentIndex(strip_idx)
        self.tab_changed.emit(strip_idx)

    def _refresh_scrollbars(self) -> None:
        t = self._tokens
        scroll_qss = (
            "QScrollArea#inspectorScroll, QWidget#inspectorViewport, QWidget#inspectorBodyHolder { background: transparent; border: none; }"
            f"QScrollBar:vertical {{ width: 5px; background: transparent; margin: 4px 1px; }}"
            f"QScrollBar::handle:vertical {{ background: {t['border_strong']}; border-radius: 2px; min-height: 40px; }}"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"
        )
        for idx in range(self._stack.count()): self._stack.widget(idx).setStyleSheet(scroll_qss)

    def _refresh(self) -> None:
        t = self._tokens
        self.setStyleSheet("QFrame#inspectorDrawer { background: transparent; border: none; }")
        self._head_line.set_color(t["border"])
        self.close_button.setIcon(_render_icon("x", t["tert"], 15))
        self.close_button.setStyleSheet(f"QToolButton {{ background: transparent; border: none; border-radius: 6px; }}QToolButton:hover {{ background: {t['hover']}; }}")
        self._refresh_scrollbars(); self.update()
