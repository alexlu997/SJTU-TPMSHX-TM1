from __future__ import annotations

from collections import OrderedDict
from hashlib import blake2b
import math
from pathlib import Path
import threading
from typing import Any

import numpy as np

from tm1.applications.protocol.framing import ProtocolError
from tm1.applications.worker.field_exchange import SURFACE_MESH_CAP_BYTES
from tm1.data_types.compute_config import ComputeConfig, _decode_canonical_settings
from tm1.data_types.numeric_inputs import non_boolean_float
from tm1.file_io.metrics_io import load_metrics
from tm1.file_io.result_io import load_result_design_field, load_result_field, load_result_header
from tm1.physical_models._native_gateway import TOPOLOGIES
from tm1.postprocess.lattice_mesh import (
    DETAIL_SAMPLES_PER_CELL,
    GradedCellUnsupportedError,
    LatticeMesh,
    MAX_SAMPLE_POINTS,
    MAX_TRIANGLES,
    MAX_VERTICES,
    MeshLimitError,
    PHASES,
    compute_sample_shape,
    extract_lattice_mesh_native,
    trilinear_sample_cell_field,
)

FORMAT = 'tm1.surface-mesh/0'
VALID_FIELDS = ('Ta', 'Tb', 'Ts')
GEOMETRY_CACHE_CAP_BYTES = 128 * 1024 * 1024  # 128 MiB
_F32_MAX = float(np.finfo(np.float32).max)


def _array_digest(value: float | np.ndarray) -> bytes:
    arr = np.ascontiguousarray(value, dtype='<f8')
    h = blake2b(digest_size=16)
    h.update(str(arr.shape).encode('ascii'))
    h.update(arr.tobytes(order='C'))
    return h.digest()


class GeometryCache:
    """Byte-bounded LRU cache for extracted TPMS surface geometry (positions, normals, indices)."""

    def __init__(self, limit_bytes: int = GEOMETRY_CACHE_CAP_BYTES):
        if limit_bytes < 0:
            raise ValueError('cache limit_bytes must be nonnegative')
        self.limit_bytes = int(limit_bytes)
        self._lock = threading.Lock()
        self._entries: OrderedDict[Any, tuple[LatticeMesh, int]] = OrderedDict()
        self.size_bytes = 0
        self.hits = 0
        self.misses = 0

    def get(self, key: Any) -> LatticeMesh | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return entry[0]

    def put(self, key: Any, mesh: LatticeMesh) -> None:
        size = mesh.nbytes
        if size <= 0 or size > self.limit_bytes:
            return
        with self._lock:
            if key in self._entries:
                self.size_bytes -= self._entries.pop(key)[1]
            self._entries[key] = (mesh, size)
            self.size_bytes += size
            while self.size_bytes > self.limit_bytes and self._entries:
                self.size_bytes -= self._entries.popitem(last=False)[1][1]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.size_bytes = 0


def _validate_phase_detail(phase: Any, detail: Any) -> tuple[str, str]:
    if not isinstance(phase, str) or phase not in PHASES:
        raise ProtocolError(-32602, 'protocol.invalid_arguments',
                            "params.phase: expected 'A', 'B', or 'S'", path='params.phase')
    if not isinstance(detail, str) or detail not in DETAIL_SAMPLES_PER_CELL:
        raise ProtocolError(-32602, 'protocol.invalid_arguments',
                            "params.detail: expected 'low', 'medium', or 'high'", path='params.detail')
    return phase, detail


def _build_descriptor(
    *,
    mesh: LatticeMesh,
    resource_id: str | None,
    source: str,
    topology: str,
    phase: str,
    delta: float | None,
    detail: str,
    byte_length: int,
    job_id: str | None = None,
    result_id: str | None = None,
    schema_version: str | None = None,
    backend_version: str | None = None,
    field: str | None = None,
) -> dict[str, Any]:
    v = mesh.vertex_count
    t = mesh.triangle_count
    pos_bytes = 12 * v
    nrm_bytes = 12 * v
    idx_bytes = 12 * t
    arrays: dict[str, Any] = {
        'positions': {'dtype': 'float32-le', 'shape': [v, 3], 'offset_bytes': 0, 'byte_length': pos_bytes},
        'normals': {'dtype': 'float32-le', 'shape': [v, 3], 'offset_bytes': pos_bytes, 'byte_length': nrm_bytes},
        'indices': {'dtype': 'uint32-le', 'shape': [t, 3], 'offset_bytes': pos_bytes + nrm_bytes, 'byte_length': idx_bytes},
    }
    if source == 'result':
        arrays['scalars'] = {
            'dtype': 'float32-le', 'shape': [v],
            'offset_bytes': pos_bytes + nrm_bytes + idx_bytes, 'byte_length': 4 * v,
        }
    return {
        'format': FORMAT,
        'resource_id': resource_id,
        'source': source,
        'job_id': job_id,
        'result_id': result_id,
        'schema_version': schema_version,
        'backend_version': backend_version,
        'topology': topology,
        'phase': phase,
        'phase_rule': mesh.phase_rule,
        'delta': delta,
        'detail': detail,
        'sample_shape': list(mesh.sample_shape),
        'length_unit': 'm',
        'domain_m': list(mesh.domain_m),
        'bounds_m': [list(mesh.bounds_m[0]), list(mesh.bounds_m[1])] if mesh.bounds_m is not None else None,
        'winding': 'ccw-outward',
        'vertex_count': v,
        'triangle_count': t,
        'field': field if source == 'result' else None,
        'unit': 'K' if source == 'result' else None,
        'order': 'C',
        'byte_length': byte_length,
        'arrays': arrays,
    }


def _extract_cached(
    cache: GeometryCache | None,
    *,
    topology: str,
    domain_m: tuple[float, float, float],
    L_mm: float | np.ndarray,
    t_mm: float | np.ndarray,
    delta: float | np.ndarray,
    phase: str,
    detail: str,
    centers_m: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> LatticeMesh:
    cell_arr = np.asarray(L_mm, dtype=np.float64)
    if cell_arr.size == 0 or not np.isfinite(cell_arr).all() or float(cell_arr.min()) <= 0.0:
        raise ProtocolError(-32000, 'geometry.invalid', 'L_mm must contain finite positive values.')
    cell_scalar = float(cell_arr.flat[0])
    if cell_arr.ndim and np.any(cell_arr != cell_scalar):
        raise ProtocolError(-32000, 'geometry.graded_l_unsupported',
                            'The lattice phase rule for graded L is undefined.')

    try:
        sample_shape = compute_sample_shape(domain_m, cell_scalar * 1e-3, detail)
    except MeshLimitError as exc:
        raise ProtocolError(-32000, 'mesh.too_large', str(exc), **exc.details) from exc
    except ValueError as exc:
        raise ProtocolError(-32000, 'geometry.invalid', str(exc)) from exc
    sample_count = math.prod(sample_shape)
    if sample_count > MAX_SAMPLE_POINTS:
        raise ProtocolError(
            -32000, 'mesh.too_large',
            f'Lattice sample grid requires {sample_count} points, exceeding cap {MAX_SAMPLE_POINTS}.',
            sample_points=sample_count, limit_sample_points=MAX_SAMPLE_POINTS,
        )

    cache_key = (
        topology,
        cell_scalar,
        domain_m,
        sample_shape,
        _array_digest(t_mm),
        _array_digest(delta),
        tuple(_array_digest(c) for c in centers_m) if centers_m is not None and (np.ndim(t_mm) > 0 or np.ndim(delta) > 0) else (),
        phase,
    )
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    try:
        mesh = extract_lattice_mesh_native(
            topology=topology,
            domain_m=domain_m,
            L_mm=cell_scalar,
            t_mm=t_mm,
            delta=delta,
            phase=phase,
            detail=detail,
            centers_m=centers_m,
            sample_shape=sample_shape,
            max_sample_points=MAX_SAMPLE_POINTS,
            max_vertices=MAX_VERTICES,
            max_triangles=MAX_TRIANGLES,
        )
    except GradedCellUnsupportedError as exc:
        raise ProtocolError(-32000, 'geometry.graded_l_unsupported', str(exc)) from exc
    except MeshLimitError as exc:
        raise ProtocolError(-32000, 'mesh.too_large', str(exc), **exc.details) from exc
    except ValueError as exc:
        raise ProtocolError(-32000, 'geometry.invalid', str(exc)) from exc

    if mesh.vertex_count > 0:
        if (not np.isfinite(mesh.positions).all()
                or not np.isfinite(mesh.normals).all()
                or mesh.bounds_m is None
                or not all(math.isfinite(v) for pt in mesh.bounds_m for v in pt)):
            raise ProtocolError(-32000, 'geometry.invalid', 'Extracted mesh contains non-finite float32 geometry.')
    if cache is not None:
        cache.put(cache_key, mesh)
    return mesh


def _publish_mesh_bytes(
    exchange,
    mesh: LatticeMesh,
    *,
    scalars: np.ndarray | None,
    job_id: str = '',
    result_id: str = '',
) -> tuple[str | None, int]:
    v = mesh.vertex_count
    t = mesh.triangle_count
    if v == 0 and t == 0:
        return None, 0
    pos = np.ascontiguousarray(mesh.positions, dtype='<f4')
    nrm = np.ascontiguousarray(mesh.normals, dtype='<f4')
    idx = np.ascontiguousarray(mesh.indices, dtype='<u4')
    sc = np.ascontiguousarray(scalars, dtype='<f4') if scalars is not None else None
    total_bytes = pos.nbytes + nrm.nbytes + idx.nbytes + (sc.nbytes if sc is not None else 0)

    def _write(stream) -> int:
        written = 0
        for arr in (pos, nrm, idx) + ((sc,) if sc is not None else ()):
            raw = arr.tobytes(order='C')
            stream.write(raw)
            written += len(raw)
        return written

    resource_id = exchange.publish_binary(
        _write,
        total_bytes,
        block_cap_bytes=SURFACE_MESH_CAP_BYTES,
        job_id=job_id,
        result_id=result_id,
        oversize_code='mesh.too_large',
    )
    return resource_id, total_bytes


def export_lattice_mesh(exchange, cache: GeometryCache | None, *, config: Any, phase: Any, detail: Any = 'medium') -> dict[str, Any]:
    """Export a setup-preview 3D TPMS lattice mesh from a case configuration."""
    if exchange is None or not exchange.enabled:
        raise ProtocolError(-32000, 'block.unavailable', 'Field exchange session is not enabled.')
    phase_str, detail_str = _validate_phase_detail(phase, detail)
    if not isinstance(config, dict):
        raise ProtocolError(-32602, 'protocol.invalid_arguments', 'params.config: expected object', path='params.config')

    try:
        cfg = ComputeConfig(**_decode_canonical_settings(ComputeConfig, config, prepared_grid=False))
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise ProtocolError(-32000, 'geometry.invalid', str(exc), field='config') from exc

    nz = cfg.solver.Nz
    if isinstance(nz, bool) or not isinstance(nz, int) or nz < 1:
        raise ProtocolError(-32000, 'geometry.invalid', 'solver.Nz must be a positive integer.')
    if nz == 1:
        raise ProtocolError(-32000, 'geometry.not_3d', 'TPMS lattice preview requires a 3D case (Nz >= 2).')

    geom = cfg.geometry
    if geom.tpms not in TOPOLOGIES:
        raise ProtocolError(-32000, 'geometry.invalid', f'Unsupported TPMS topology: {geom.tpms!r}.')
    if geom.Lz_m is None:
        raise ProtocolError(-32000, 'geometry.not_3d', 'TPMS lattice preview requires positive geometry.Lz_m.')
    try:
        domain_m = (non_boolean_float(geom.L_dom_m), non_boolean_float(geom.H_dom_m), non_boolean_float(geom.Lz_m))
        L_mm = non_boolean_float(geom.L_cell_mm)
        t_mm = non_boolean_float(geom.t_wall_mm)
        delta = non_boolean_float(geom.delta_levelset)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(-32000, 'geometry.invalid', str(exc)) from exc
    if (any(not math.isfinite(v) or v <= 0.0 for v in (*domain_m, L_mm, t_mm))
            or not math.isfinite(delta)
            or any(v > _F32_MAX for v in domain_m)):
        raise ProtocolError(-32000, 'geometry.invalid', 'Geometry dimensions must be finite positive float32-representable numbers.')
    if 2.0 * t_mm >= L_mm:
        raise ProtocolError(-32000, 'geometry.invalid', 'Wall thickness must satisfy 2*t < L.')

    if cfg.zones.enabled:
        raise ProtocolError(-32000, 'geometry.graded_l_unsupported',
                            'Setup lattice preview supports uniform cell geometry; solve the case for graded fields.')

    mesh = _extract_cached(
        cache,
        topology=geom.tpms,
        domain_m=domain_m,
        L_mm=L_mm,
        t_mm=t_mm,
        delta=delta,
        phase=phase_str,
        detail=detail_str,
    )
    resource_id, byte_length = _publish_mesh_bytes(exchange, mesh, scalars=None)
    return _build_descriptor(
        mesh=mesh,
        resource_id=resource_id,
        source='config',
        topology=geom.tpms,
        phase=phase_str,
        delta=delta,
        detail=detail_str,
        byte_length=byte_length,
    )


def export_surface_mesh(
    exchange,
    cache: GeometryCache | None,
    *,
    job_snapshot: dict[str, Any],
    expected_result_id: Any,
    phase: Any,
    field: Any,
    detail: Any = 'medium',
) -> dict[str, Any]:
    """Export a 3D TPMS surface mesh colored by a saved temperature field from a completed job."""
    if exchange is None or not exchange.enabled:
        raise ProtocolError(-32000, 'block.unavailable', 'Field exchange session is not enabled.')
    phase_str, detail_str = _validate_phase_detail(phase, detail)
    if not isinstance(expected_result_id, str) or not expected_result_id:
        raise ProtocolError(-32602, 'protocol.invalid_arguments',
                            'params.expected_result_id: nonempty string required', path='params.expected_result_id')
    if not isinstance(field, str) or field not in VALID_FIELDS:
        raise ProtocolError(-32602, 'protocol.invalid_arguments',
                            "params.field: expected 'Ta', 'Tb', or 'Ts'", path='params.field')

    job_id = job_snapshot['job_id']
    if job_snapshot.get('route') not in ('run.full', 'run.resume') or job_snapshot.get('state') != 'completed':
        raise ProtocolError(-32000, 'result.not_ready',
                            'Surface mesh export requires a completed run.full or run.resume job.', job_id=job_id)

    outputs = job_snapshot.get('outputs') or {}
    result_raw, metrics_raw = outputs.get('result'), outputs.get('metrics')
    if not result_raw or not metrics_raw:
        raise ProtocolError(-32000, 'result.missing',
                            'Completed job is missing registered result or metrics output.', job_id=job_id)
    result_path, metrics_path = Path(result_raw), Path(metrics_raw)
    if not result_path.is_file() or not metrics_path.is_file():
        raise ProtocolError(-32000, 'result.missing',
                            'Registered result or metrics file does not exist.', job_id=job_id)

    try:
        header = load_result_header(result_path, include_model_parameters=False)
        metrics = load_metrics(metrics_path)
    except Exception as exc:
        raise ProtocolError(-32000, 'result.invalid', 'Failed to read saved result metadata.', job_id=job_id) from exc

    result_id = str(header.result_id)
    if result_id != expected_result_id:
        raise ProtocolError(-32000, 'result.identity_mismatch',
                            'Expected result_id does not match saved result header.', job_id=job_id)
    if str(metrics.source_result_id) != result_id:
        raise ProtocolError(-32000, 'result.identity_mismatch',
                            'Saved metrics source_result_id does not match saved result header.', job_id=job_id)

    axis_order = list(header.grid.get('axis_order', ()))
    if header.grid.get('length_unit') != 'm':
        raise ProtocolError(-32000, 'result.invalid', 'Unsupported result grid length_unit.', job_id=job_id)
    if axis_order == ['x', 'y']:
        raise ProtocolError(-32000, 'geometry.not_3d', 'Surface mesh export requires a 3D result (Nz >= 2).', job_id=job_id)
    if axis_order != ['x', 'y', 'z']:
        raise ProtocolError(-32000, 'result.invalid', 'Unsupported result grid axis_order.', job_id=job_id)

    edges_m: list[np.ndarray] = []
    centers_m_list: list[np.ndarray] = []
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
        edges_m.append(stored_edges)
        centers_m_list.append(0.5 * (stored_edges[:-1] + stored_edges[1:]))
        cell_shape.append(int(widths.size))

    if cell_shape[2] < 2:
        raise ProtocolError(-32000, 'geometry.not_3d', 'Surface mesh export requires a 3D result (Nz >= 2).', job_id=job_id)
    domain_m = (float(edges_m[0][-1]), float(edges_m[1][-1]), float(edges_m[2][-1]))
    centers_m = (centers_m_list[0], centers_m_list[1], centers_m_list[2])

    params = header.metadata.get('parameters')
    if not isinstance(params, dict) and not hasattr(params, 'get'):
        raise ProtocolError(-32000, 'result.invalid', 'Saved result is missing geometry parameters.', job_id=job_id)
    topology = str(params.get('tpms_type', ''))
    if topology not in TOPOLOGIES:
        raise ProtocolError(-32000, 'result.invalid', f'Unsupported saved TPMS topology: {topology!r}.', job_id=job_id)
    if 'delta_levelset' not in params or params.get('delta_levelset') is None:
        raise ProtocolError(-32000, 'result.invalid', 'Saved result is missing delta_levelset.', job_id=job_id)
    try:
        delta = non_boolean_float(params['delta_levelset'])
    except (TypeError, ValueError) as exc:
        raise ProtocolError(-32000, 'result.invalid', 'Invalid saved delta_levelset.', job_id=job_id) from exc
    if not math.isfinite(delta) or any(v > _F32_MAX for v in domain_m):
        raise ProtocolError(-32000, 'result.invalid', 'Saved delta_levelset and domain extents must be finite.', job_id=job_id)

    def _check_selection(sel, expected_unit: str, label: str) -> np.ndarray:
        if str(sel.source_result_id) != result_id:
            raise ProtocolError(-32000, 'result.identity_mismatch', f'{label} identity disagrees with header.', job_id=job_id)
        if sel.name != label or sel.unit != expected_unit or sel.association != 'cell' or list(sel.axes) != axis_order or list(sel.shape) != cell_shape:
            raise ProtocolError(-32000, 'result.invalid', f'{label} layout disagrees with header.', job_id=job_id)
        if (sel.grid.get('length_unit') != 'm'
                or list(sel.grid.get('axis_order', ())) != axis_order
                or any(not np.array_equal(np.asarray(sel.grid.get(ax + '_edges'), dtype='<f8'), ed)
                       for ax, ed in zip(axis_order, edges_m))):
            raise ProtocolError(-32000, 'result.invalid', f'{label} grid edges disagree with header.', job_id=job_id)
        arr = np.ascontiguousarray(sel.values, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ProtocolError(-32000, 'result.invalid', f'{label} contains non-finite values.', job_id=job_id)
        return arr

    try:
        L_sel = load_result_design_field(result_path, 'L_field_m')
        t_sel = load_result_design_field(result_path, 't_field_m')
    except KeyError as exc:
        raise ProtocolError(-32000, 'result.field_missing', f'Required design field {exc.args[0]} is missing.', job_id=job_id) from exc
    except Exception as exc:
        raise ProtocolError(-32000, 'result.invalid', 'Failed to read saved design fields.', job_id=job_id) from exc

    L_mm = _check_selection(L_sel, 'm', 'L_field_m') * 1e3
    t_mm = _check_selection(t_sel, 'm', 't_field_m') * 1e3
    if not (np.isfinite(L_mm).all() and np.isfinite(t_mm).all()
            and bool(np.all(L_mm > 0.0)) and bool(np.all(t_mm > 0.0))
            and bool(np.all(2.0 * t_mm < L_mm))):
        raise ProtocolError(-32000, 'result.invalid',
                            'Saved L_field_m and t_field_m must satisfy 0 < 2*t < L on every cell.', job_id=job_id)

    try:
        field_sel = load_result_field(result_path, field)
    except KeyError as exc:
        raise ProtocolError(-32000, 'result.field_missing', f'Required field {field} is missing.', job_id=job_id, field=field) from exc
    except Exception as exc:
        raise ProtocolError(-32000, 'result.invalid', f'Failed to read field {field}.', job_id=job_id, field=field) from exc

    field_values = _check_selection(field_sel, 'K', field)

    mesh = _extract_cached(
        cache,
        topology=topology,
        domain_m=domain_m,
        L_mm=L_mm,
        t_mm=t_mm,
        delta=delta,
        phase=phase_str,
        detail=detail_str,
        centers_m=centers_m,
    )

    if mesh.vertex_count > 0:
        sampled = trilinear_sample_cell_field(field_values, centers_m, mesh.positions)
        if not np.isfinite(sampled).all() or float(np.max(np.abs(sampled))) > _F32_MAX:
            raise ProtocolError(-32000, 'result.invalid', f'Sampled {field} values contain non-finite float32 entries.', job_id=job_id, field=field)
        scalars_f32 = np.ascontiguousarray(sampled, dtype='<f4')
    else:
        scalars_f32 = None

    resource_id, byte_length = _publish_mesh_bytes(
        exchange, mesh, scalars=scalars_f32, job_id=job_id, result_id=result_id,
    )
    return _build_descriptor(
        mesh=mesh,
        resource_id=resource_id,
        source='result',
        topology=topology,
        phase=phase_str,
        delta=delta,
        detail=detail_str,
        byte_length=byte_length,
        job_id=job_id,
        result_id=result_id,
        schema_version=str(header.schema_version),
        backend_version=str(header.backend_version),
        field=field,
    )


def export_lattice_mesh_handler(service, *, config, phase, detail='medium'):
    return export_lattice_mesh(service.exchange, service.mesh_cache, config=config, phase=phase, detail=detail)


def export_surface_mesh_handler(service, *, job_id, expected_result_id, phase, field, detail='medium'):
    if not isinstance(job_id, str) or not job_id:
        raise ProtocolError(-32602, 'protocol.invalid_arguments', 'params.job_id: nonempty string required', path='params.job_id')
    snapshot = service.store.get(job_id).snapshot()
    return export_surface_mesh(
        service.exchange, service.mesh_cache,
        job_snapshot=snapshot, expected_result_id=expected_result_id,
        phase=phase, field=field, detail=detail,
    )
