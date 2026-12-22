from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import threading
from typing import Any

import numpy as np

from tm1.applications.protocol.framing import ProtocolError
from tm1.file_io.metrics_io import load_metrics
from tm1.file_io.output_lock import hold_lock
from tm1.file_io.result_io import load_result_field, load_result_header

FORMAT = 'tm1.field-block/0'
FIELD_BLOCK_CAP_BYTES = 64 * 1024 * 1024    # 64 MiB single field block
SURFACE_MESH_CAP_BYTES = 128 * 1024 * 1024  # 128 MiB single surface mesh
SESSION_CAP_BYTES = 128 * 1024 * 1024       # 128 MiB shared Worker exchange session cap
MAX_SAFE_INT = (1 << 53) - 1
REQUIRED_FIELDS = ('Ta', 'Tb', 'Ts')
_HEX32_RE = re.compile(r'^[0-9a-f]{32}$')
_ENV_ROOT = 'TM1_FIELD_EXCHANGE_ROOT'


@dataclass
class _BlockEntry:
    paths: list[Path]
    byte_length: int
    job_id: str
    result_id: str
    failed_unlink: bool = False


class FieldExchange:
    """Session-scoped binary field-block publisher enforcing tm1.field-block/0."""

    def __init__(self, root: str | Path | None = None, *, cap_bytes: int = SESSION_CAP_BYTES):
        raw_root = root if root is not None else os.environ.get(_ENV_ROOT)
        self.cap_bytes = int(cap_bytes)
        self._lock = threading.Lock()
        self._reserved_bytes = 0
        self._blocks: dict[str, _BlockEntry] = {}
        self.session_token: str | None = None
        self.session_dir: Path | None = None
        self._lock_cm = None
        if raw_root:
            base = Path(raw_root).expanduser().resolve()
            base.mkdir(parents=True, exist_ok=True)
            token = secrets.token_hex(16)
            session_dir = base / token
            session_dir.mkdir(mode=0o700, exist_ok=False)
            lock_cm = hold_lock(session_dir / 'session.lock')
            lock_cm.__enter__()
            self.session_token = token
            self.session_dir = session_dir
            self._lock_cm = lock_cm

    @property
    def enabled(self) -> bool:
        return self.session_dir is not None and self.session_token is not None

    def _reserve(self, nbytes: int, *, block_cap_bytes: int | None = None, oversize_code: str = 'block.too_large') -> None:
        effective_cap = self.cap_bytes if block_cap_bytes is None else min(self.cap_bytes, int(block_cap_bytes))
        if nbytes <= 0 or nbytes > effective_cap:
            raise ProtocolError(
                -32000, oversize_code,
                f'Exchange block requires {nbytes} bytes, exceeding cap {effective_cap} bytes.',
                required_bytes=nbytes, limit_bytes=effective_cap,
            )
        with self._lock:
            self._retry_failed_unlinks_locked()
            if self._reserved_bytes + nbytes > self.cap_bytes:
                raise ProtocolError(
                    -32000, 'block.busy',
                    'Active exchange reservations leave insufficient session capacity.',
                    required_bytes=nbytes, limit_bytes=self.cap_bytes,
                    reserved_bytes=self._reserved_bytes,
                )
            self._reserved_bytes += nbytes

    def publish_binary(
        self,
        write_stream,
        total_bytes: int,
        *,
        block_cap_bytes: int | None = None,
        job_id: str = '',
        result_id: str = '',
        oversize_code: str = 'block.too_large',
    ) -> str:
        """Atomically reserve, write, sync, link, and register one immutable binary exchange file."""
        if not self.enabled or self.session_dir is None:
            raise ProtocolError(-32000, 'block.unavailable', 'Field exchange session is not enabled.')
        if total_bytes > MAX_SAFE_INT:
            effective_cap = self.cap_bytes if block_cap_bytes is None else min(self.cap_bytes, int(block_cap_bytes))
            raise ProtocolError(
                -32000, oversize_code,
                'Exchange block size exceeds safe integer limit.',
                required_bytes=total_bytes, limit_bytes=effective_cap,
            )
        self._reserve(total_bytes, block_cap_bytes=block_cap_bytes, oversize_code=oversize_code)
        reserved = True
        resource_id = ''
        tmp_path: Path | None = None
        final_path: Path | None = None
        tmp_created = False
        linked = False
        try:
            resource_id = secrets.token_hex(16)
            tmp_path = self.session_dir / f'.tmp-{resource_id}.bin'
            final_path = self.session_dir / f'{resource_id}.bin'
            try:
                fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                tmp_created = True
                with os.fdopen(fd, 'wb') as stream:
                    written = write_stream(stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                if written != total_bytes or tmp_path.stat().st_size != total_bytes:
                    raise OSError('Written exchange block length does not match descriptor.')
                os.link(tmp_path, final_path)
                linked = True
                tmp_path.unlink()
                tmp_created = False
            except OSError as exc:
                details = {'job_id': job_id} if job_id else {}
                raise ProtocolError(-32000, 'block.io', 'Failed to publish exchange block.', **details) from exc

            with self._lock:
                self._blocks[resource_id] = _BlockEntry(
                    paths=[final_path], byte_length=total_bytes, job_id=job_id, result_id=result_id,
                )
            reserved = False
            return resource_id
        finally:
            if reserved:
                owned: list[Path] = []
                if tmp_created and tmp_path is not None:
                    owned.append(tmp_path)
                if linked and final_path is not None:
                    owned.append(final_path)
                stuck: list[Path] = []
                for path in owned:
                    try:
                        if path.exists():
                            path.unlink()
                    except OSError:
                        stuck.append(path)
                if stuck:
                    with self._lock:
                        self._blocks[f'failed-{resource_id}'] = _BlockEntry(
                            paths=stuck, byte_length=total_bytes, job_id=job_id,
                            result_id=result_id, failed_unlink=True,
                        )
                else:
                    self._unreserve(total_bytes)

    def _unreserve(self, nbytes: int) -> None:
        with self._lock:
            self._reserved_bytes = max(0, self._reserved_bytes - nbytes)

    def _retry_failed_unlinks_locked(self) -> None:
        for rid in [k for k, entry in self._blocks.items() if entry.failed_unlink]:
            entry = self._blocks[rid]
            remaining: list[Path] = []
            for path in entry.paths:
                try:
                    if path.exists():
                        path.unlink()
                except OSError:
                    remaining.append(path)
            entry.paths = remaining
            if not remaining:
                self._reserved_bytes = max(0, self._reserved_bytes - entry.byte_length)
                del self._blocks[rid]

    def export_job(self, job_snapshot: dict[str, Any], *, expected_result_id: str | None = None) -> dict[str, Any]:
        if not self.enabled or self.session_dir is None:
            raise ProtocolError(-32000, 'block.unavailable', 'Field exchange session is not enabled.')

        job_id = job_snapshot['job_id']
        if job_snapshot.get('route') not in ('run.full', 'run.resume') or job_snapshot.get('state') != 'completed':
            raise ProtocolError(
                -32000, 'result.not_ready',
                'Field block export requires a completed run.full or run.resume job.',
                job_id=job_id,
            )

        outputs = job_snapshot.get('outputs') or {}
        result_raw = outputs.get('result')
        metrics_raw = outputs.get('metrics')
        if not result_raw or not metrics_raw:
            raise ProtocolError(
                -32000, 'result.missing',
                'Completed job is missing registered result or metrics output.',
                job_id=job_id,
            )
        result_path, metrics_path = Path(result_raw), Path(metrics_raw)
        if not result_path.is_file() or not metrics_path.is_file():
            raise ProtocolError(
                -32000, 'result.missing',
                'Registered result or metrics file does not exist.',
                job_id=job_id,
            )

        try:
            header = load_result_header(result_path, include_model_parameters=False)
            metrics = load_metrics(metrics_path)
        except Exception as exc:
            raise ProtocolError(-32000, 'result.invalid', 'Failed to read saved result metadata.', job_id=job_id) from exc

        result_id = str(header.result_id)
        if expected_result_id is not None and result_id != expected_result_id:
            raise ProtocolError(
                -32000, 'result.identity_mismatch',
                'Expected result_id does not match saved result header.',
                job_id=job_id,
            )
        if str(metrics.source_result_id) != result_id:
            raise ProtocolError(
                -32000, 'result.identity_mismatch',
                'Saved metrics source_result_id does not match saved result header.',
                job_id=job_id,
            )

        axis_order = list(header.grid.get('axis_order', ()))
        if axis_order not in (['x', 'y'], ['x', 'y', 'z']) or header.grid.get('length_unit') != 'm':
            raise ProtocolError(-32000, 'result.invalid', 'Unsupported result grid axis_order or length_unit.', job_id=job_id)
        dimension = len(axis_order)

        edge_arrays: list[tuple[str, np.ndarray]] = []
        cell_shape: list[int] = []
        for axis in axis_order:
            widths = np.asarray(header.grid['d' + axis], dtype=np.float64)
            stored_raw = header.grid.get(axis + '_edges')
            if stored_raw is None:
                raise ProtocolError(-32000, 'result.invalid', f'Missing stored grid edges on axis {axis}.', job_id=job_id)
            stored_edges = np.asarray(stored_raw, dtype='<f8')
            if widths.ndim != 1 or widths.size < 1 or not np.isfinite(widths).all() or np.any(widths <= 0.0):
                raise ProtocolError(-32000, 'result.invalid', f'Invalid grid spacing on axis {axis}.', job_id=job_id)
            if (stored_edges.ndim != 1 or stored_edges.size != widths.size + 1
                    or not np.isfinite(stored_edges).all() or stored_edges[0] != 0.0
                    or not np.all(np.diff(stored_edges) > 0.0)):
                raise ProtocolError(-32000, 'result.invalid', f'Invalid stored grid edges on axis {axis}.', job_id=job_id)
            reconstructed = np.r_[0.0, np.cumsum(widths)].astype('<f8', copy=False)
            if not np.array_equal(stored_edges, reconstructed):
                raise ProtocolError(-32000, 'result.invalid', f'Stored grid edges disagree with widths on axis {axis}.', job_id=job_id)
            edge_arrays.append((axis, np.ascontiguousarray(stored_edges, dtype='<f8')))
            cell_shape.append(int(widths.size))

        for name in REQUIRED_FIELDS:
            if name not in header.available_fields:
                raise ProtocolError(-32000, 'result.field_missing', f'Required field {name} is missing.', job_id=job_id, field=name)
            meta = header.field_metadata.get(name) or {}
            if meta.get('unit') != 'K' or meta.get('location') != 'cell' or list(meta.get('axes', ())) != axis_order:
                raise ProtocolError(-32000, 'result.invalid', f'Invalid field metadata for {name}.', job_id=job_id, field=name)

        # Checked size calculation BEFORE reading any field arrays or writing bytes.
        edge_count = sum(n + 1 for n in cell_shape)
        cell_count = math.prod(cell_shape)
        total_values = edge_count + len(REQUIRED_FIELDS) * cell_count
        total_bytes = total_values * 8
        if total_bytes > MAX_SAFE_INT:
            raise ProtocolError(
                -32000, 'block.too_large',
                'Field block size exceeds safe integer limit.',
                required_bytes=total_bytes, limit_bytes=min(self.cap_bytes, FIELD_BLOCK_CAP_BYTES),
            )

        self._reserve(total_bytes, block_cap_bytes=FIELD_BLOCK_CAP_BYTES)
        reserved = True
        resource_id = ''
        tmp_path: Path | None = None
        final_path: Path | None = None
        tmp_created = False
        linked = False
        try:
            resource_id = secrets.token_hex(16)
            tmp_path = self.session_dir / f'.tmp-{resource_id}.bin'
            final_path = self.session_dir / f'{resource_id}.bin'
            loaded_fields: list[tuple[str, np.ndarray]] = []
            for name in REQUIRED_FIELDS:
                try:
                    sel = load_result_field(result_path, name)
                except KeyError as exc:
                    raise ProtocolError(-32000, 'result.field_missing', f'Required field {name} is missing.', job_id=job_id, field=name) from exc
                except Exception as exc:
                    raise ProtocolError(-32000, 'result.invalid', f'Failed to read field {name}.', job_id=job_id, field=name) from exc
                if str(sel.source_result_id) != result_id:
                    raise ProtocolError(-32000, 'result.identity_mismatch', f'Field {name} identity disagrees with header.', job_id=job_id, field=name)
                if sel.unit != 'K' or sel.association != 'cell' or list(sel.axes) != axis_order or list(sel.shape) != cell_shape:
                    raise ProtocolError(-32000, 'result.invalid', f'Field {name} layout disagrees with header.', job_id=job_id, field=name)
                if (sel.grid.get('length_unit') != 'm'
                        or list(sel.grid.get('axis_order', ())) != axis_order
                        or any(
                            not np.array_equal(np.asarray(sel.grid.get(axis + '_edges'), dtype='<f8'), expected_edges)
                            or not np.array_equal(np.asarray(sel.grid.get('d' + axis), dtype=np.float64), np.asarray(header.grid['d' + axis], dtype=np.float64))
                            for axis, expected_edges in edge_arrays
                        )):
                    raise ProtocolError(-32000, 'result.invalid', f'Field {name} grid edges disagree with header.', job_id=job_id, field=name)
                arr = np.ascontiguousarray(sel.values, dtype='<f8')
                if not np.isfinite(arr).all():
                    raise ProtocolError(-32000, 'result.invalid', f'Field {name} contains non-finite values.', job_id=job_id, field=name)
                loaded_fields.append((name, arr))

            edges_desc: list[dict[str, Any]] = []
            fields_desc: list[dict[str, Any]] = []
            offset = 0
            try:
                fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                tmp_created = True
                with os.fdopen(fd, 'wb') as stream:
                    for axis, arr in edge_arrays:
                        raw = arr.tobytes(order='C')
                        stream.write(raw)
                        edges_desc.append({'axis': axis, 'shape': [int(arr.size)], 'offset_bytes': offset})
                        offset += len(raw)
                    for name, arr in loaded_fields:
                        raw = arr.tobytes(order='C')
                        stream.write(raw)
                        fields_desc.append({
                            'name': name, 'unit': 'K', 'association': 'cell-centered',
                            'component': None, 'shape': list(cell_shape), 'offset_bytes': offset,
                        })
                        offset += len(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                if offset != total_bytes or tmp_path.stat().st_size != total_bytes:
                    raise OSError('Written field block length does not match descriptor.')
                os.link(tmp_path, final_path)
                linked = True
                tmp_path.unlink()
                tmp_created = False
            except OSError as exc:
                raise ProtocolError(-32000, 'block.io', 'Failed to publish field block.', job_id=job_id) from exc

            with self._lock:
                self._blocks[resource_id] = _BlockEntry(
                    paths=[final_path], byte_length=total_bytes, job_id=job_id, result_id=result_id,
                )
            reserved = False
            return {
                'format': FORMAT,
                'resource_id': resource_id,
                'job_id': job_id,
                'result_id': result_id,
                'schema_version': str(header.schema_version),
                'backend_version': str(header.backend_version),
                'dimension': dimension,
                'axis_order': axis_order,
                'cell_shape': cell_shape,
                'length_unit': 'm',
                'dtype': 'float64-le',
                'order': 'C',
                'byte_length': total_bytes,
                'edges': edges_desc,
                'fields': fields_desc,
            }
        finally:
            if reserved:
                owned: list[Path] = []
                if tmp_created and tmp_path is not None:
                    owned.append(tmp_path)
                if linked and final_path is not None:
                    owned.append(final_path)
                stuck: list[Path] = []
                for path in owned:
                    try:
                        if path.exists():
                            path.unlink()
                    except OSError:
                        stuck.append(path)
                if stuck:
                    with self._lock:
                        self._blocks[f'failed-{resource_id}'] = _BlockEntry(
                            paths=stuck, byte_length=total_bytes, job_id=job_id,
                            result_id=result_id, failed_unlink=True,
                        )
                else:
                    self._unreserve(total_bytes)

    def release(self, resource_id: str) -> dict[str, bool]:
        if not isinstance(resource_id, str) or not _HEX32_RE.match(resource_id):
            raise ProtocolError(-32602, 'protocol.invalid_arguments', 'params.resource_id: expected 32 lowercase hex digits', path='params.resource_id')
        with self._lock:
            entry = self._blocks.get(resource_id)
            if entry is None:
                return {'released': False}
            remaining: list[Path] = []
            for path in entry.paths:
                try:
                    if path.exists():
                        path.unlink()
                except OSError:
                    remaining.append(path)
            entry.paths = remaining
            if remaining:
                entry.failed_unlink = True
                raise ProtocolError(-32000, 'block.io', 'Failed to unlink field block.')
            self._reserved_bytes = max(0, self._reserved_bytes - entry.byte_length)
            del self._blocks[resource_id]
            return {'released': True}

    def close(self) -> None:
        with self._lock:
            self._blocks.clear()
            self._reserved_bytes = 0
        if self._lock_cm is not None:
            try:
                self._lock_cm.__exit__(None, None, None)
            except Exception:
                pass
            self._lock_cm = None
        if self.session_dir is not None and self.session_dir.exists():
            shutil.rmtree(self.session_dir, ignore_errors=True)
            self.session_dir = None
            self.session_token = None


def export_field_block(service, *, job_id, expected_result_id=None):
    if not isinstance(job_id, str) or not job_id:
        raise ProtocolError(-32602, 'protocol.invalid_arguments', 'params.job_id: nonempty string required', path='params.job_id')
    if expected_result_id is not None and (not isinstance(expected_result_id, str) or not expected_result_id):
        raise ProtocolError(-32602, 'protocol.invalid_arguments', 'params.expected_result_id: nonempty string required', path='params.expected_result_id')
    snapshot = service.store.get(job_id).snapshot()
    return service.exchange.export_job(snapshot, expected_result_id=expected_result_id)


def release_block(service, *, resource_id):
    return service.exchange.release(resource_id)
