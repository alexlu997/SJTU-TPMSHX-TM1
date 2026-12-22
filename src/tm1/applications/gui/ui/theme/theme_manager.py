from __future__ import annotations

from typing import Any, Dict, Optional

from PySide6.QtCore import QObject

class ThemeManager(QObject):

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._styles: Optional[Dict[str, Any]] = None

    def _theme_module(self):
        from tm1.applications.gui.ui.theme import theme as _theme
        return _theme

    def current_styles(self) -> Dict[str, Any]:
        if self._styles is None:
            self._styles = self._theme_module()._build_styles()
        return self._styles

    def current_theme_name(self) -> str:
        return self._theme_module().get_theme_name()

    def palette(self) -> Dict[str, Any]:
        return self._theme_module().get_theme()

    def style(self, key: str, default: Any = '') -> Any:
        return self.current_styles().get(key, default)

    def __repr__(self) -> str:
        return f'<ThemeManager theme={self.current_theme_name()!r}>'
