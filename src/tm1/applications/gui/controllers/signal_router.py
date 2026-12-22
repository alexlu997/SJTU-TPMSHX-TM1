from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

from PySide6.QtCore import QObject

SignalLike = Any   # bound signal object — Qt offers no public type alias

@dataclass
class _Connection:
    signal_obj: SignalLike
    slot: Callable[..., Any]
    sender_ref: Optional[weakref.ReferenceType] = None
    alive: bool = True

class SignalRouter(QObject):

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._connections: List[_Connection] = []

    def connect(self, signal: SignalLike, slot: Callable[..., Any],
                sender: Optional[QObject] = None) -> bool:
        try:
            signal.connect(slot)
        except (TypeError, RuntimeError):
            return False
        ref = weakref.ref(sender) if sender is not None else None
        self._connections.append(_Connection(
            signal_obj=signal, slot=slot, sender_ref=ref))
        return True

    def adopt(self, signal: SignalLike, slot: Callable[..., Any],
              sender: Optional[QObject] = None) -> None:
        ref = weakref.ref(sender) if sender is not None else None
        self._connections.append(_Connection(
            signal_obj=signal, slot=slot, sender_ref=ref))

    def disconnect_all(self) -> int:
        n = 0
        for c in self._connections:
            if not c.alive:
                continue
            if self._safe_disconnect(c):
                n += 1
        return n

    def _safe_disconnect(self, c: _Connection) -> bool:
        if c.sender_ref is not None and c.sender_ref() is None:
            c.alive = False
            return False
        try:
            c.signal_obj.disconnect(c.slot)
        except (TypeError, RuntimeError):
            c.alive = False
            return False
        c.alive = False
        return True

    def count(self, alive_only: bool = True) -> int:
        if alive_only:
            return sum(1 for c in self._connections if c.alive)
        return len(self._connections)

    def __repr__(self) -> str:
        return (f'<SignalRouter alive={self.count()} '
                f'total={self.count(alive_only=False)}>')
