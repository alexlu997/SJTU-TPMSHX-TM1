from __future__ import annotations

class UIBuilderMixin:

    def _install_undo_stack(self):
        from PySide6.QtGui import QUndoStack, QUndoCommand, QShortcut, QKeySequence

        class _FieldEditCmd(QUndoCommand):
            def __init__(self, le, old, new, cache, name):
                super().__init__(f"edit {name}")
                self._le = le
                self._old = old
                self._new = new
                self._cache = cache
                self._name = name

            def _apply(self, value):
                self._le.blockSignals(True)
                self._le.setText(value)
                self._le.blockSignals(False)
                self._cache[self._name] = value
                try:
                    self._le.editingFinished.emit()
                except Exception:
                    pass

            def undo(self):
                self._apply(self._old)

            def redo(self):
                self._apply(self._new)

        self._undo_stack = QUndoStack(self)
        self._undo_stack.setUndoLimit(200)
        self._undo_last = {}

        for name in self.case_files.SESSION_LINE_EDITS:
            le = getattr(self, name, None)
            if le is None:
                continue
            self._undo_last[name] = le.text()

            def _on_finished(le=le, name=name):
                cur = le.text()
                prev = self._undo_last.get(name, cur)
                if cur != prev:
                    self._undo_stack.push(
                        _FieldEditCmd(le, prev, cur, self._undo_last, name))
            le.editingFinished.connect(_on_finished)
            self.signals.adopt(le.editingFinished, _on_finished,
                                sender=le)

        sc_u = QShortcut(QKeySequence.StandardKey.Undo, self)
        sc_u.activated.connect(self._undo_stack.undo)
        self.signals.adopt(sc_u.activated, self._undo_stack.undo,
                            sender=sc_u)
        sc_r = QShortcut(QKeySequence.StandardKey.Redo, self)
        sc_r.activated.connect(self._undo_stack.redo)
        self.signals.adopt(sc_r.activated, self._undo_stack.redo,
                            sender=sc_r)

    def _install_field_help(self):
        for attr, html in self._FIELD_HELP.items():
            le = getattr(self, attr, None)
            if le is None:
                continue
            try:
                le.setToolTip(html)
            except Exception:
                pass
