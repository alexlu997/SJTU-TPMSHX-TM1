"""Non-persistent controls shared by numerical execution entry points."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from copy import copy
from dataclasses import dataclass, replace
import os
from pathlib import Path
import sys
import threading
from typing import Callable, Iterator

from tm1.run_control.cancellation import CancelledError
from tm1.run_control.provenance import PUBLISHED_LIBRARY_DIR, SOURCE_ROOT


class CallbackErrorObserver:
    """Scope-owned callback error recorder that releases its function on exit."""

    __slots__ = ('_record', '_parent')

    def __init__(
        self,
        record: Callable[[BaseException], None],
        parent: CallbackErrorObserver | None,
    ) -> None:
        self._record: Callable[[BaseException], None] | None = record
        self._parent = parent

    def notify(
        self,
        exc: BaseException,
        *,
        stop_at: CallbackErrorObserver | None = None,
    ) -> None:
        """Report exc to this observer and active enclosing observers before stop_at."""
        current: CallbackErrorObserver | None = self
        while current is not None and current is not stop_at:
            record = current._record
            if record is not None:
                record(exc)
            current = current._parent

    def close(self) -> None:
        """Invalidate this scope and release its recorder function."""
        self._record = None


_CALLBACK_ERROR_OBSERVER: ContextVar[CallbackErrorObserver | None] = ContextVar(
    'tm1_callback_error_observer', default=None,
)
_DISPATCH_LOCAL = threading.local()


def _active_from(current: CallbackErrorObserver | None) -> CallbackErrorObserver | None:
    while current is not None and current._record is None:
        current = current._parent
    return current


def active_callback_error_observer() -> CallbackErrorObserver | None:
    """Return the innermost still-active observer in this context, or None."""
    return _active_from(_CALLBACK_ERROR_OBSERVER.get())


def bind_callback_error_observer(
    control: RunControl,
    observer: CallbackErrorObserver,
) -> RunControl:
    """Return a shallow copy of control bound to observer for one native run."""
    bound = copy(control)
    object.__setattr__(bound, '_callback_error_observer', observer)
    return bound


def enter_callback_error_dispatch(
    observer: CallbackErrorObserver,
) -> tuple[
    CallbackErrorObserver | None,
    CallbackErrorObserver | None,
    Token[CallbackErrorObserver | None],
]:
    """Activate observer's live chain for one callback dispatch on this thread."""
    active = _active_from(observer)
    prev_boundary: CallbackErrorObserver | None = getattr(_DISPATCH_LOCAL, 'boundary', None)
    obs_token = _CALLBACK_ERROR_OBSERVER.set(active)
    _DISPATCH_LOCAL.boundary = active
    return active, prev_boundary, obs_token


def exit_callback_error_dispatch(
    prev_boundary: CallbackErrorObserver | None,
    obs_token: Token[CallbackErrorObserver | None],
) -> None:
    """Restore the executing thread's observer and boundary after one callback dispatch."""
    _DISPATCH_LOCAL.boundary = prev_boundary
    _CALLBACK_ERROR_OBSERVER.reset(obs_token)


@contextmanager
def observe_callback_errors(record: Callable[[BaseException], None]) -> Iterator[None]:
    """Observe exceptions raised directly by RunControl callbacks in this scope."""
    observer = CallbackErrorObserver(record, active_callback_error_observer())
    token = _CALLBACK_ERROR_OBSERVER.set(observer)
    try:
        yield
    finally:
        observer.close()
        _CALLBACK_ERROR_OBSERVER.reset(token)


@dataclass(frozen=True)
class RunControl:
    """Non-persistent execution controls; never part of CaseData."""

    backend: str = "cpp"
    progress: Callable[[int], None] | None = None
    cancel_check: Callable[[], bool] | None = None
    iteration: Callable[[str], None] | None = None
    outer_iteration: Callable[[int, int], None] | None = None
    residual: Callable[[str, int, float], None] | None = None
    # Host-local library location; never persisted as part of CaseData.
    native_library: str | None = None
    native_table_directory: str | None = None
    cpu_threads: int | None = None

    def __post_init__(self) -> None:
        if self.backend != "cpp":
            raise ValueError(f"unsupported backend: {self.backend}; the Python numerical backend has been retired")
        if self.cpu_threads is not None and (type(self.cpu_threads) is not int or self.cpu_threads < 1):
            raise ValueError('cpu_threads must be a positive integer or None')

    def native_cpu_threads(self) -> int:
        """Resolve the native limit within the logical CPUs on this host."""
        return min(self.cpu_threads or 8, os.cpu_count() or 1)

    def check_cancelled(self) -> None:
        if self.cancel_check is not None:
            observer: CallbackErrorObserver | None = getattr(self, '_callback_error_observer', None)
            if observer is None:
                observer = active_callback_error_observer()
            active: CallbackErrorObserver | None = None
            prev_boundary: CallbackErrorObserver | None = None
            obs_token: Token[CallbackErrorObserver | None] | None = None
            if observer is not None:
                active, prev_boundary, obs_token = enter_callback_error_dispatch(observer)
            try:
                cancelled = self.cancel_check()
            except BaseException as exc:
                if active is not None:
                    active.notify(exc, stop_at=prev_boundary)
                raise
            finally:
                if obs_token is not None:
                    exit_callback_error_dispatch(prev_boundary, obs_token)
            if cancelled:
                raise CancelledError("Solver cancelled by user")

    def report_progress(self, percent: int) -> None:
        if self.progress is not None:
            observer: CallbackErrorObserver | None = getattr(self, '_callback_error_observer', None)
            if observer is None:
                observer = active_callback_error_observer()
            active: CallbackErrorObserver | None = None
            prev_boundary: CallbackErrorObserver | None = None
            obs_token: Token[CallbackErrorObserver | None] | None = None
            if observer is not None:
                active, prev_boundary, obs_token = enter_callback_error_dispatch(observer)
            try:
                self.progress(percent)
            except BaseException as exc:
                if active is not None:
                    active.notify(exc, stop_at=prev_boundary)
                raise
            finally:
                if obs_token is not None:
                    exit_callback_error_dispatch(prev_boundary, obs_token)


def resolve_control(control):
    """Resolve host paths outside the portable case and saved configuration."""
    library = control.native_library
    tables = control.native_table_directory
    if library is None:
        names = {'darwin': '_tm1_solver.abi3.so', 'win32': '_tm1_solver.pyd'}
        if sys.platform not in names:
            raise ValueError(f'no default native library for {sys.platform}; set native_library')
        if getattr(sys, 'frozen', False):
            library = Path(sys._MEIPASS) / 'native' / names[sys.platform]
        else:
            platform_dir = {'darwin': 'macos-arm64', 'win32': 'windows-x64'}[sys.platform]
            library = PUBLISHED_LIBRARY_DIR / platform_dir / names[sys.platform]
            if tables is None:
                tables = SOURCE_ROOT / '.cache/native-deps/tables'
    return replace(control, native_library=str(Path(library).expanduser().resolve()),
        native_table_directory=str(Path(tables).expanduser().resolve()) if tables is not None else None)
