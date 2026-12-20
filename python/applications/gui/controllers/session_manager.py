from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, List, Optional, TextIO
from uuid import uuid4

from PySide6.QtCore import QObject

from tm1.applications.gui.controllers.user_storage import user_data_dir
from tm1.run_control.logutil import get_logger

_log = get_logger(__name__)

SCHEMA_VERSION = 1

class SessionManager(QObject):

    SCHEMA_VERSION = SCHEMA_VERSION
    VALID_WORKSPACES = ('A', 'B', 'C')

    def __init__(self, base_dir: Optional[os.PathLike] = None,
                 parent: Optional[QObject] = None):
        super().__init__(parent)
        if base_dir is None:
            base_dir = user_data_dir()
        self._base = Path(base_dir)
        self._unrestored_files: set[Path] = set()
        self.last_user_presets_error: Optional[str] = None

    @property
    def base_dir(self) -> Path:
        return self._base

    def session_path(self, workspace: str = 'A') -> Path:
        if workspace not in self.VALID_WORKSPACES:
            raise ValueError(
                f"unknown workspace: {workspace!r} "
                f"(expected one of {self.VALID_WORKSPACES})")
        if workspace == 'A':
            return self._base / '.last_session.json'
        return self._base / f'.last_session_{workspace}.json'

    def presets_path(self) -> Path:
        return self._base / '.user_presets.json'

    def workspace_marker_path(self) -> Path:
        return self._base / '.workspace'

    def load_session(self, workspace: str = 'A') -> Optional[Dict[str, Any]]:
        path = self.session_path(workspace)
        if not path.exists():
            return None
        try:
            with open(path, 'r', encoding='utf-8') as f:
                payload = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.quarantine_session(workspace)
            return None
        except OSError as error:
            self._unrestored_files.add(path)
            _log.warning("Could not read session %s: %s", path, error)
            return None
        if not isinstance(payload, dict):
            self.quarantine_session(workspace)
            return None
        self._unrestored_files.discard(path)
        payload.setdefault('schema_version', 0)
        return payload

    def quarantine_session(self, workspace: str = 'A') -> Optional[Path]:
        return self._preserve_unrestored(self.session_path(workspace))

    def _preserve_unrestored(self, path: Path) -> Optional[Path]:
        self._unrestored_files.add(path)
        if not path.exists():
            self._unrestored_files.discard(path)
            return None
        backup = self._quarantine_corrupt(path)
        if backup is not None:
            self._unrestored_files.discard(path)
        return backup

    def _quarantine_corrupt(self, path: Path) -> Optional[Path]:
        backup = path.with_name(f"{path.name}.corrupt-{uuid4().hex}")
        try:
            path.rename(backup)
        except OSError as error:
            _log.warning("Could not preserve user file %s: %s", path, error)
            return None
        return backup

    def _atomic_write_json(self, path: Path, data: Any) -> bool:
        return self._atomic_write(path, lambda f: json.dump(data, f, indent=2))

    def _atomic_write(self, path: Path, write: Callable[[TextIO], Any]) -> bool:
        tmp = None
        try:
            fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                write(f)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except (OSError, AttributeError):
                    pass
            os.replace(tmp, path)
            return True
        except OSError:
            return False
        finally:
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def save_session(self, payload: Dict[str, Any],
                     workspace: str = 'A') -> bool:
        if not isinstance(payload, dict):
            raise TypeError(f"payload must be dict, got {type(payload).__name__}")
        out = dict(payload)
        out['schema_version'] = SCHEMA_VERSION
        path = self.session_path(workspace)
        if path in self._unrestored_files:
            self.quarantine_session(workspace)
            if path in self._unrestored_files:
                return False
        if self._atomic_write_json(path, out):
            return True
        return False

    def load_user_presets(self) -> List[Dict[str, Any]]:
        path = self.presets_path()
        self.last_user_presets_error = None
        if not path.exists():
            return []
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            presets = data.get('presets', []) if isinstance(data, dict) else None
            if not isinstance(presets, list) or any(not isinstance(p, dict) for p in presets):
                self._preserve_unrestored(path)
                self.last_user_presets_error = f"无效的预设文件结构：{path.name}"
                return []
            self._unrestored_files.discard(path)
            return list(presets)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._preserve_unrestored(path)
            self.last_user_presets_error = f"预设文件解析失败：{exc}"
            return []
        except OSError as exc:
            self._unrestored_files.add(path)
            self.last_user_presets_error = f"无法读取预设文件：{exc}"
            return []

    def save_user_presets(self, presets: List[Dict[str, Any]]) -> bool:
        if not isinstance(presets, list):
            raise TypeError(
                f"presets must be list, got {type(presets).__name__}")
        path = self.presets_path()
        if path in self._unrestored_files:
            self._preserve_unrestored(path)
            if path in self._unrestored_files:
                return False
        if self._atomic_write_json(
                path,
                {'schema_version': SCHEMA_VERSION, 'presets': presets}):
            return True
        return False

    def get_active_workspace(self) -> str:
        path = self.workspace_marker_path()
        if not path.exists():
            return 'A'
        try:
            content = path.read_text(encoding='utf-8').strip().upper()
        except UnicodeDecodeError:
            self._quarantine_corrupt(path)
            return 'A'
        except OSError:
            return 'A'
        return content if content in self.VALID_WORKSPACES else 'A'

    def set_active_workspace(self, workspace: str) -> bool:
        if workspace not in self.VALID_WORKSPACES:
            raise ValueError(
                f"unknown workspace: {workspace!r} "
                f"(expected one of {self.VALID_WORKSPACES})")
        return self._atomic_write(self.workspace_marker_path(), lambda f: f.write(workspace))

    def __repr__(self) -> str:
        return (f'<SessionManager base={self._base} '
                f'active_ws={self.get_active_workspace()} '
                f'schema_v{SCHEMA_VERSION}>')
