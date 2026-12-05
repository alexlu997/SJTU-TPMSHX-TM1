"""Admit the exact paths and selectors in a trusted public record publication."""
from dataclasses import dataclass
import json
import ntpath
import os
from pathlib import Path, PureWindowsPath
import stat
import sys


FORMAT = 'tm1_public_records_v1'
_MEMBERS = {
    'field_result': ({'case_manifest', 'case_payload'}, {'metrics_file'}),
    'run': ({'case_manifest', 'case_payload'}, {'result_file', 'metrics_file'}),
    'quick_design': ({'row'}, set()),
    'bo_condition': ({'history_index', 'batch_file', 'condition_id'}, {'result_file'}),
}
_SELECTORS = ('row', 'history_index', 'condition_id')


def _reserved_name(component):
    # Python 3.13 moved the Windows device-name check from pathlib to ntpath.
    if hasattr(ntpath, 'isreserved'):
        return ntpath.isreserved(component)
    return PureWindowsPath(component).is_reserved()


def relative_name(value: str) -> Path:
    """Parse a portable relative name before any file-system operation."""
    if not isinstance(value, str) or not value or '\0' in value:
        raise ValueError('invalid public member name')
    windows = PureWindowsPath(value)
    parts = value.replace('\\', '/').split('/')
    if (windows.drive or windows.root or any(
            part in ('', '.', '..') or ':' in part or part.endswith((' ', '.'))
            or _reserved_name(part) for part in parts)):
        raise ValueError('public member must be a relative file name')
    return Path(*parts)


def _local_info(path: Path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError('links are not valid public members')
    return info


def _canonical_path(path: Path) -> Path:
    if sys.platform == 'darwin':
        import fcntl

        # A case-insensitive APFS volume preserves the on-disk spelling in F_GETPATH.
        descriptor = os.open(path, os.O_EVTONLY | os.O_NOFOLLOW)
        try:
            buffer = bytes(os.fpathconf(descriptor, 'PC_PATH_MAX'))
            name = fcntl.fcntl(descriptor, fcntl.F_GETPATH, buffer)
            return Path(os.fsdecode(name.partition(b'\0')[0]))
        finally:
            os.close(descriptor)
    return path.resolve(strict=True)


def _file(root: Path, relative: Path):
    path = root
    for part in relative.parts:
        path = path / part
        info = _local_info(path)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError('expected an ordinary file inside the public record root')
    resolved = _canonical_path(path)
    # Compare exact components, including case and long names.
    if resolved.parts != root.parts + relative.parts:
        raise ValueError('expected the canonical name of an ordinary file inside the public record root')
    return resolved, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


@dataclass(frozen=True)
class PublicEntry:
    root: Path
    kind: str
    origin: str
    files: dict[str, Path]
    stamps: dict[str, tuple[int, int, int, int]]
    row: int | None = None
    history_index: int | None = None
    condition_id: str | None = None

    def member(self, role: str) -> Path:
        """Recheck each component when a selected reader requests this member."""
        path, stamp = _file(self.root, self.files[role])
        if stamp != self.stamps[role]:
            raise ValueError('the enrolled publication changed during startup')
        return path

    def companion(self, role: str, owner: str, *names: str) -> Path:
        """Admit a saved relative name only if this entry declares the same member."""
        selected = self.files[owner].parent.joinpath(*(relative_name(name) for name in names))
        enrolled = self.files.get(role)
        if enrolled is None or selected.parts != enrolled.parts:
            raise ValueError('saved companion differs from the enrolled member')
        return self.member(role)


def _parse(root, raw):
    if (not isinstance(raw, dict) or not isinstance(raw.get('kind'), str)
            or raw['kind'] not in _MEMBERS or raw.get('origin') not in ('air_2d', 'synthetic')):
        raise ValueError('invalid public record kind or origin')
    kind = raw['kind']
    required, optional = _MEMBERS[kind]
    required = required | {'kind', 'file', 'origin'}
    if not required <= raw.keys() <= required | optional:
        raise ValueError('missing or unknown public record member')
    if kind == 'run' and 'metrics_file' in raw and 'result_file' not in raw:
        raise ValueError('run metrics require a result file')
    for key in ('row', 'history_index'):
        if key in raw and (type(raw[key]) is not int or raw[key] < 0):
            raise ValueError('invalid public row selector')
    if 'condition_id' in raw and (not isinstance(raw['condition_id'], str) or not raw['condition_id'].strip()):
        raise ValueError('invalid public condition selector')
    paths = {key: relative_name(raw[key]) for key in raw.keys() - {'kind', 'origin', *_SELECTORS}}
    expected = {'run': 'run.json', 'quick_design': 'quick_design.json', 'bo_condition': 'optimization.json'}
    if kind in expected and paths['file'].name != expected[kind]:
        raise ValueError('file does not identify a finished record of the declared kind')
    stamps = {role: _file(root, path)[1] for role, path in paths.items()}
    return PublicEntry(root, kind, raw['origin'], paths, stamps, **{key: raw[key] for key in _SELECTORS if key in raw})


def _unique_keys(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError('duplicate public manifest key')
    return row


def read_publication(root: Path | None) -> list[PublicEntry]:
    """Read the manifest and validate every declared member before serving requests."""
    if root is None:
        return []
    try:
        root_mode = _local_info(root).st_mode
    except FileNotFoundError:
        return []
    if not stat.S_ISDIR(root_mode):
        raise ValueError('the public record root must be a directory')
    root = _canonical_path(root)
    try:
        manifest, _ = _file(root, Path('manifest.json'))
    except FileNotFoundError:
        return []
    document = json.loads(manifest.read_text(encoding='utf-8'), object_pairs_hook=_unique_keys)
    if (not isinstance(document, dict) or set(document) != {'format', 'entries'}
            or document['format'] != FORMAT or not isinstance(document['entries'], list)):
        raise ValueError('invalid public record manifest')
    entries = [_parse(root, raw) for raw in document['entries']]
    selectors = set()
    for entry in entries:
        selector = (entry.kind, entry.stamps['file'][:2], entry.row, entry.history_index, entry.condition_id)
        if selector in selectors:
            raise ValueError('duplicate public record selector')
        selectors.add(selector)
    return entries
