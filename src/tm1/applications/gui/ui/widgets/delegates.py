from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QStyledItemDelegate

class SelectAllDelegate(QStyledItemDelegate):

    def createEditor(self, parent, option, index):
        editor = super().createEditor(parent, option, index)
        if hasattr(editor, 'selectAll'):
            def _select_all_safe(_e=editor):
                try:
                    _e.selectAll()
                except (RuntimeError, AttributeError):
                    pass
            QTimer.singleShot(0, _select_all_safe)
        return editor
