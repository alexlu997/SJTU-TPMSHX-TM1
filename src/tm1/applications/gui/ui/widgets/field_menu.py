from __future__ import annotations

from collections import deque

from PySide6.QtWidgets import QApplication

from tm1.applications.gui.ui.shell.window_config import LINE_EDITS

def install_field_menus(window):
    window._field_history = {}

    for attr in window.case_files.SESSION_LINE_EDITS:
        le = getattr(window, attr, None)
        if le is None:
            continue
        _attach_context_menu(window, le, attr)
        _attach_history_tracker(window, le, attr)

def _attach_context_menu(window, le, attr):

    def _ctx(event):
        menu = le.createStandardContextMenu()
        theme = window.theme.palette()
        menu.setStyleSheet(
            f"QMenu{{background:{theme['card_bg']}; color:{theme['fg']};"
            f"border:1px solid {theme['card_border']}; padding:4px;}}"
            "QMenu::item{padding:6px 20px;}"
            f"QMenu::item:selected{{background:{theme['accent_primary']}; color:{theme['tab_on_fg']};}}"
            f"QMenu::item:disabled{{color:{theme['sub_fg']};}}")
        menu.addSeparator()

        act_revert = menu.addAction("恢复默认算例值")
        act_revert.triggered.connect(
            lambda: _revert_field_to_default(window, le, attr))

        spec = LINE_EDITS[attr]
        unit_txt = spec.unit if spec.family != 'count' else ''
        if spec.family == 'temp' and window._temp_unit == 'C':
            unit_txt = '°C'
        unit_label = f" [{unit_txt}]" if unit_txt else ""
        act_expr = menu.addAction(f"Copy with unit{unit_label}")
        act_expr.triggered.connect(
            lambda: _copy_with_unit(le, unit_txt))

        hist = list(window._field_history.get(attr, []))
        if hist:
            sub = menu.addMenu("Recent values")
            for v in hist:
                a = sub.addAction(v)
                a.triggered.connect(
                    lambda _c=False, val=v, _le=le:
                    (_le.setText(val), _le.editingFinished.emit()))

        menu.exec(le.mapToGlobal(event.pos()))
        event.accept()

    le.contextMenuEvent = _ctx

def _attach_history_tracker(window, le, attr):
    def _push():
        txt = le.text().strip()
        if not txt:
            return
        hist = window._field_history.setdefault(attr, deque(maxlen=5))
        if txt in hist:
            try:
                hist.remove(txt)
            except ValueError:
                pass
        hist.appendleft(txt)
    le.editingFinished.connect(_push)

def _revert_field_to_default(window, le, attr):
    from tm1.applications.gui.ui.panels.case_files import shanghai_field_defaults
    defaults = shanghai_field_defaults(is_3d=window.combo_dim.currentIndex() == 1)
    val = defaults.get(attr)
    if val is None:
        window.dialogs.notify(f"{attr} 无默认算例值。", kind="info", duration_ms=3000)
        return
    if attr in ('le_TinA', 'le_TinB'):
        window._set_temp_K(le, val)
        val = le.text()
    else:
        le.setText(val)
    try:
        le.editingFinished.emit()
    except Exception:
        pass
    window.dialogs.notify(f"{attr} 已恢复默认算例值（{val}）。", kind="info", duration_ms=4000)

def _copy_with_unit(le, unit_txt):
    txt = le.text().strip()
    if not txt:
        return
    clip = QApplication.clipboard()
    clip.setText(f"{txt} {unit_txt}".strip())
