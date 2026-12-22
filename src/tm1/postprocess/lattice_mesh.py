from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from tm1.data_types.numeric_inputs import non_boolean_float, reject_boolean
from tm1.physical_models._native_gateway import TOPOLOGIES, _native_geometry
from tm1.physical_models.tpms_geometry import lattice_cell_size, signed_wall_grid

DETAIL_SAMPLES_PER_CELL: dict[str, float] = {
    'low': 4.5,
    'medium': 8.0,
    'high': 12.0,
}
PHASES: tuple[str, ...] = ('A', 'B', 'S')
MAX_SAMPLE_POINTS = 4_000_000
MAX_VERTICES = 2_500_000
MAX_TRIANGLES = 4_000_000


class MeshLimitError(ValueError):
    """Raised when a lattice mesh request exceeds sample, vertex, or triangle caps."""

    def __init__(self, message: str, **details: Any):
        super().__init__(message)
        self.details = details


class GradedCellUnsupportedError(ValueError):
    """Raised when a spatially varying L_mm field has no defined lattice phase rule."""


@dataclass(frozen=True)
class LatticeMesh:
    positions: np.ndarray       # float32 (V, 3), meters
    normals: np.ndarray         # float32 (V, 3), unit outward
    indices: np.ndarray         # uint32 (T, 3), 0-based CCW outward
    sample_shape: tuple[int, int, int]
    domain_m: tuple[float, float, float]
    bounds_m: tuple[tuple[float, float, float], tuple[float, float, float]] | None
    phase_rule: str

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0])

    @property
    def nbytes(self) -> int:
        return int(self.positions.nbytes + self.normals.nbytes + self.indices.nbytes)


def phase_rule_text(phase: str, delta: float | None = 0.0) -> str:
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    if delta is not None and delta == 0.0:
        return {'A': 'φ < -C', 'B': 'φ > +C', 'S': '|φ| ≤ C'}[phase]
    return {'A': 'φ < δ - C', 'B': 'φ > δ + C', 'S': '|φ - δ| ≤ C'}[phase]


def compute_sample_shape(domain_m: Sequence[float], cell_m: float, detail: str) -> tuple[int, int, int]:
    if detail not in DETAIL_SAMPLES_PER_CELL:
        raise ValueError(f"detail must be 'low', 'medium', or 'high', got {detail!r}")
    if len(domain_m) != 3:
        raise ValueError('domain_m must contain three positive lengths')
    cell = non_boolean_float(cell_m)
    if not math.isfinite(cell) or cell <= 0.0:
        raise ValueError('cell_m must be finite and positive')
    density = DETAIL_SAMPLES_PER_CELL[detail]
    shape: list[int] = []
    for span in domain_m:
        s = non_boolean_float(span)
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError('domain_m must contain finite positive lengths')
        ratio = s * density / cell
        if not math.isfinite(ratio) or ratio > MAX_SAMPLE_POINTS:
            raise MeshLimitError(
                'Lattice sample count along an axis overflows the sample limit.',
                limit_sample_points=MAX_SAMPLE_POINTS,
            )
        n = max(2, int(round(ratio)) + 1)
        shape.append(n)
    return (shape[0], shape[1], shape[2])


def _axis_brackets(centers: np.ndarray, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if centers.ndim != 1 or centers.size < 1:
        raise ValueError('cell centers must be a nonempty 1D array')
    if centers.size == 1:
        z = np.zeros(coords.shape, dtype=np.intp)
        return z, z, np.zeros(coords.shape, dtype=np.float64)
    clipped = np.clip(coords, centers[0], centers[-1])
    i1 = np.clip(np.searchsorted(centers, clipped, side='right'), 1, centers.size - 1)
    i0 = i1 - 1
    denom = centers[i1] - centers[i0]
    weight = (clipped - centers[i0]) / denom
    return i0, i1, weight


def trilinear_sample_cell_field(
    values: np.ndarray,
    centers_m: tuple[np.ndarray, np.ndarray, np.ndarray],
    points_m: np.ndarray,
) -> np.ndarray:
    """Trilinearly sample a 3D cell-centered field at arbitrary points in meters with boundary clamping."""
    arr = np.asarray(reject_boolean(values), dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f'expected 3D cell field, got shape {arr.shape}')
    expected = tuple(int(c.size) for c in centers_m)
    if arr.shape != expected:
        raise ValueError(f'field shape {arr.shape} disagrees with cell centers {expected}')
    pts = np.asarray(points_m, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f'points_m must have shape (N, 3), got {pts.shape}')
    if pts.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    out = np.empty(pts.shape[0], dtype=np.float64)
    chunk = 65_536
    cx, cy, cz = (np.asarray(c, dtype=np.float64) for c in centers_m)
    for start in range(0, pts.shape[0], chunk):
        end = min(start + chunk, pts.shape[0])
        block = pts[start:end]
        ix0, ix1, wx = _axis_brackets(cx, block[:, 0])
        iy0, iy1, wy = _axis_brackets(cy, block[:, 1])
        iz0, iz1, wz = _axis_brackets(cz, block[:, 2])
        omx, omy, omz = 1.0 - wx, 1.0 - wy, 1.0 - wz
        c00 = arr[ix0, iy0, iz0] * omz + arr[ix0, iy0, iz1] * wz
        c01 = arr[ix0, iy1, iz0] * omz + arr[ix0, iy1, iz1] * wz
        c10 = arr[ix1, iy0, iz0] * omz + arr[ix1, iy0, iz1] * wz
        c11 = arr[ix1, iy1, iz0] * omz + arr[ix1, iy1, iz1] * wz
        c0 = c00 * omy + c01 * wy
        c1 = c10 * omy + c11 * wy
        out[start:end] = c0 * omx + c1 * wx
    return out


def _contraction_order(source_shape: tuple[int, int, int], target_shape: tuple[int, int, int]) -> tuple[int, int, int]:
    """Contract shrinking axes before expanding axes so every intermediate fits max(src, dst)."""
    return tuple(sorted((0, 1, 2), key=lambda d: (target_shape[d] / source_shape[d], d)))


def trilinear_sample_grid(
    values: np.ndarray,
    centers_m: tuple[np.ndarray, np.ndarray, np.ndarray],
    axes_m: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Separably trilinear-sample a 3D cell field onto a rectilinear (nx, ny, nz) grid."""
    arr = np.asarray(reject_boolean(values), dtype=np.float64)
    if arr.ndim == 0:
        return arr
    if arr.ndim != 3:
        raise ValueError(f'expected scalar or 3D cell field, got shape {arr.shape}')
    centers = tuple(np.asarray(c, dtype=np.float64) for c in centers_m)
    src_shape = (centers[0].size, centers[1].size, centers[2].size)
    if arr.shape != src_shape:
        raise ValueError(f'field shape {arr.shape} disagrees with cell centers {src_shape}')
    axes = tuple(np.asarray(a, dtype=np.float64) for a in axes_m)
    dst_shape = (axes[0].size, axes[1].size, axes[2].size)
    brackets = tuple(_axis_brackets(c, a) for c, a in zip(centers, axes))
    max_elements = max(arr.size, math.prod(dst_shape))

    current = arr
    for axis in _contraction_order(src_shape, dst_shape):
        i0, i1, w = brackets[axis]
        next_shape = list(current.shape)
        next_shape[axis] = w.size
        if math.prod(next_shape) > max_elements:
            raise MeshLimitError(
                'Intermediate trilinear sampling grid exceeded memory bound.',
                intermediate_elements=math.prod(next_shape),
                limit_elements=max_elements,
            )
        w_shape = [1, 1, 1]
        w_shape[axis] = w.size
        w_view = w.reshape(w_shape)
        omw_view = (1.0 - w).reshape(w_shape)
        left = np.take(current, i0, axis=axis)
        left *= omw_view
        right = np.take(current, i1, axis=axis)
        right *= w_view
        left += right
        del right
        current = left
    return np.ascontiguousarray(current, dtype=np.float64)


def _uniform_or_grid(
    value: float | np.ndarray,
    centers_m: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    axes_m: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> float | np.ndarray:
    arr = np.asarray(reject_boolean(value), dtype=np.float64)
    if arr.ndim == 0:
        return float(arr)
    if np.all(arr == arr.flat[0]):
        return float(arr.flat[0])
    if centers_m is None:
        raise ValueError('spatially varying t_mm or delta requires 3D cell centers')
    return trilinear_sample_grid(arr, centers_m, axes_m)


def extract_lattice_mesh_native(
    *,
    topology: str,
    domain_m: Sequence[float],
    L_mm: float | np.ndarray,
    t_mm: float | np.ndarray,
    delta: float | np.ndarray = 0.0,
    phase: str = 'S',
    detail: str = 'medium',
    centers_m: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    sample_shape: tuple[int, int, int] | None = None,
    max_sample_points: int = MAX_SAMPLE_POINTS,
    max_vertices: int = MAX_VERTICES,
    max_triangles: int = MAX_TRIANGLES,
) -> LatticeMesh:
    """Extract a closed 3D TPMS surface mesh in meters via the native _tm1_geometry kernel."""
    if topology not in TOPOLOGIES:
        raise ValueError(f"topology must be 'Diamond' or 'Gyroid', got {topology!r}")
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    cell_mm, reason = lattice_cell_size(L_mm)
    if reason is not None or cell_mm is None:
        raise GradedCellUnsupportedError(reason or 'The lattice phase rule for graded L is undefined.')

    dom = tuple(non_boolean_float(v) for v in domain_m)
    if len(dom) != 3 or any(not math.isfinite(v) or v <= 0.0 for v in dom):
        raise ValueError('domain_m must contain three finite positive lengths')
    if sample_shape is not None:
        if len(sample_shape) != 3 or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) for n in sample_shape):
            raise ValueError('sample_shape must contain three integers >= 2')
        shape = (int(sample_shape[0]), int(sample_shape[1]), int(sample_shape[2]))
    else:
        shape = compute_sample_shape(dom, cell_mm * 1e-3, detail)
    if any(n < 2 for n in shape):
        raise ValueError('sample_shape must contain three integers >= 2')
    sample_count = math.prod(shape)
    if sample_count > max_sample_points:
        raise MeshLimitError(
            f'Lattice sample grid requires {sample_count} points, exceeding cap {max_sample_points}.',
            sample_points=sample_count, limit_sample_points=max_sample_points,
        )

    axes_m = tuple(np.linspace(0.0, span, n, dtype=np.float64) for span, n in zip(dom, shape))
    walls_input = _uniform_or_grid(t_mm, centers_m, axes_m)
    delta_input = _uniform_or_grid(delta, centers_m, axes_m)
    delta_scalar = float(delta_input) if np.ndim(delta_input) == 0 else None

    try:
        raw = _native_geometry.lattice_surface(
            topology, cell_mm, tuple(v * 1e3 for v in dom), shape,
            walls_input, delta_input, phase,
            max_sample_points=max_sample_points,
            max_vertices=max_vertices,
            max_triangles=max_triangles,
        )
    except OverflowError as exc:
        raise MeshLimitError(str(exc), max_vertices=max_vertices, max_triangles=max_triangles) from exc

    positions = raw['positions']
    normals = raw['normals']
    indices = raw['indices']
    if positions.shape[0] > 0:
        lo = tuple(float(v) for v in positions.min(axis=0))
        hi = tuple(float(v) for v in positions.max(axis=0))
        bounds_m = (lo, hi)
    else:
        bounds_m = None

    return LatticeMesh(
        positions=positions,
        normals=normals,
        indices=indices,
        sample_shape=shape,
        domain_m=dom,
        bounds_m=bounds_m,
        phase_rule=phase_rule_text(phase, delta_scalar),
    )


def extract_lattice_mesh_vtk_reference(
    *,
    topology: str,
    domain_m: Sequence[float],
    L_mm: float | np.ndarray,
    t_mm: float | np.ndarray,
    delta: float | np.ndarray = 0.0,
    phase: str = 'S',
    detail: str = 'medium',
    centers_m: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    sample_shape: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """Qt-free VTK/PyVista golden reference extractor matching lattice_worker._geometry (in meters)."""
    import pyvista as pv
    from vtkmodules.vtkFiltersCore import vtkStaticCleanPolyData

    cell_mm, reason = lattice_cell_size(L_mm)
    if reason is not None or cell_mm is None:
        raise GradedCellUnsupportedError(reason or 'The lattice phase rule for graded L is undefined.')
    dom = tuple(non_boolean_float(v) for v in domain_m)
    lengths_mm = tuple(v * 1e3 for v in dom)
    shape = (
        tuple(int(n) for n in sample_shape)
        if sample_shape is not None
        else compute_sample_shape(dom, cell_mm * 1e-3, detail)
    )
    axes_m = tuple(np.linspace(0.0, span, n, dtype=np.float64) for span, n in zip(dom, shape))
    walls_input = _uniform_or_grid(t_mm, centers_m, axes_m)
    delta_input = _uniform_or_grid(delta, centers_m, axes_m)
    samples, err = signed_wall_grid(topology, cell_mm, lengths_mm, shape, walls_input, delta_input)
    if err is not None or samples is None:
        raise ValueError(err or 'signed_wall_grid failed')
    spacing_mm = tuple(span / (n - 1) for span, n in zip(lengths_mm, shape))

    def _contour(values: np.ndarray):
        grid = pv.ImageData(dimensions=values.shape, spacing=spacing_mm)
        grid.point_data['wall'] = values.ravel(order='F')
        return grid.contour([0.0], scalars='wall', method='flying_edges', compute_scalars=False)

    fields = ([samples['phi'] - samples['lower']] if phase != 'B' else []) + (
        [samples['phi'] - samples['upper']] if phase != 'A' else []
    )
    pieces = [_contour(f) for f in fields]
    if phase in ('A', 'S'):
        pieces[-1].flip_faces(inplace=True)
    inward = -1 if phase == 'A' else 0
    for axis, span_mm in enumerate(lengths_mm):
        for index in (0, -1):
            face = fields[0].take(index, axis=axis)
            outer = fields[1].take(index, axis=axis) if phase == 'S' else np.full_like(face, 1.0 if phase == 'A' else -1.0)
            cap = _contour(np.stack((face, outer), axis=axis))
            if cap.n_points:
                cap.points[:, axis] = 0.0 if index == 0 else span_mm
                if index == inward:
                    cap.flip_faces(inplace=True)
                pieces.append(cap)
    non_empty = [p for p in pieces if p.n_cells > 0]
    if not non_empty:
        return {'positions_m': np.empty((0, 3), dtype=np.float64), 'area_m2': 0.0, 'n_cells': 0, 'bounds_m': None}
    clean = vtkStaticCleanPolyData()
    clean.SetInputData(pv.merge(non_empty, merge_points=False))
    clean.SetTolerance(8 * np.finfo(float).eps)
    clean.ConvertPolysToLinesOff()
    clean.Update()
    mesh = pv.wrap(clean.GetOutput()).triangulate()
    pts_m = np.asarray(mesh.points, dtype=np.float64) * 1e-3
    bounds_m = (tuple(float(v) for v in pts_m.min(axis=0)), tuple(float(v) for v in pts_m.max(axis=0))) if pts_m.shape[0] else None
    return {
        'positions_m': pts_m,
        'area_m2': float(mesh.area) * 1e-6,
        'n_cells': int(mesh.n_cells),
        'bounds_m': bounds_m,
        'mesh_mm': mesh,
    }
