from collections import OrderedDict
from dataclasses import dataclass
from hashlib import blake2b
import os
from threading import Event
import numpy as np
import pyvista as pv
from PySide6.QtCore import QObject, QThreadPool, Qt, Signal, Slot
from scipy.interpolate import RegularGridInterpolator
from vtkmodules.vtkFiltersCore import vtkStaticCleanPolyData
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.physical_models.tpms_geometry import lattice_cell_size, signed_wall_grid
from tm1.run_control.cancellation import CancelledError

_DETAIL = {'low': 4.5, 'medium': 8, 'high': 12}
_STAGES = ('采样 φ', '壁面', '封口', '法线', '着色')

def _physical_memory_bytes():
    if os.name == 'nt':
        from ctypes import WinError, byref, c_ulonglong, windll
        kib = c_ulonglong()
        if not windll.kernel32.GetPhysicallyInstalledSystemMemory(byref(kib)): raise WinError()
        return kib.value * 1024
    return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')

@dataclass(frozen=True, kw_only=True)
class LatticeRequest:
    result_id: str; field_name: str; topology: str; phase: str
    dx: np.ndarray; dy: np.ndarray; dz: np.ndarray; field: np.ndarray
    L_mm: float | np.ndarray; t_mm: float | np.ndarray
    delta: float | np.ndarray = 0.; detail: str = 'medium'

    def __post_init__(self):
        for name in ('dx', 'dy', 'dz', 'field', 'L_mm', 't_mm', 'delta'):
            v = np.array(reject_boolean(getattr(self, name)), dtype=np.float64, order='C', copy=True)
            v.flags.writeable = False; object.__setattr__(self, name, v)
        widths = (self.dx, self.dy, self.dz)
        if any(w.ndim != 1 or not w.size or not np.isfinite(w).all() or np.any(w <= 0.) for w in widths):
            raise ValueError('dx, dy and dz must contain finite positive cell widths')
        shape = tuple(w.size for w in widths)
        if self.field.shape != shape: raise ValueError(f'the recorded field must have cell shape {shape}')
        for name in ('L_mm', 't_mm', 'delta'):
            v = getattr(self, name)
            if v.shape not in ((), shape): raise ValueError(f'{name} must be scalar or have cell shape {shape}')
            if v.ndim and np.all(v == v.flat[0]): object.__setattr__(self, name, v.flat[0])
        if self.phase not in ('A', 'B', 'S') or self.detail not in _DETAIL:
            raise ValueError('select phase A, B or S and detail low, medium or high')

def _check_cancel(cancel):
    if cancel.is_set(): raise CancelledError()

def _sample_cells(values, centers, coordinates):
    if np.ndim(values) == 0: return values
    return RegularGridInterpolator(centers, values)(tuple(np.clip(x, ax[0], ax[-1]) for x, ax in zip(coordinates, centers)))

def _contour(values, spacing):
    grid = pv.ImageData(dimensions=values.shape, spacing=spacing)
    grid.point_data['wall'] = values.ravel(order='F')
    return grid.contour([0.], scalars='wall', method='flying_edges', compute_scalars=False)

def _geometry(request, cell, centers, lengths, stage, cancel):
    stage(1)
    axes = [np.linspace(0., span, max(1, round(span * _DETAIL[request.detail] / cell)) + 1) for span in lengths]
    pts = np.ix_(*axes)
    samples, _ = signed_wall_grid(request.topology, cell, lengths, tuple(map(len, axes)),
                                  _sample_cells(request.t_mm, centers, pts), _sample_cells(request.delta, centers, pts))
    spacing = tuple(ax[1] for ax in axes)
    stage(2)
    fields = ([samples['phi'] - samples['lower']] if request.phase != 'B' else []) + (
        [samples['phi'] - samples['upper']] if request.phase != 'A' else [])
    del samples
    pieces = []
    for f in fields: _check_cancel(cancel); pieces.append(_contour(f, spacing))
    if request.phase in ('A', 'S'): pieces[-1].flip_faces(inplace=True)
    stage(3)
    inward = -1 if request.phase == 'A' else 0
    for axis, span in enumerate(lengths):
        for index in (0, -1):
            _check_cancel(cancel)
            face = fields[0].take(index, axis=axis)
            outer = fields[1].take(index, axis=axis) if request.phase == 'S' else np.full_like(face, 1. if request.phase == 'A' else -1.)
            cap = _contour(np.stack((face, outer), axis=axis), spacing)
            cap.points[:, axis] = 0. if index == 0 else span
            if index == inward: cap.flip_faces(inplace=True)
            pieces.append(cap)
    clean = vtkStaticCleanPolyData()
    clean.SetInputData(pv.merge(pieces, merge_points=False))
    clean.SetTolerance(8 * np.finfo(float).eps); clean.ConvertPolysToLinesOff(); clean.Update()
    mesh = pv.wrap(clean.GetOutput()).triangulate()
    stage(4)
    if mesh.n_cells:
        mesh.compute_normals(point_normals=True, cell_normals=False, consistent_normals=False, split_vertices=False, inplace=True)
    return mesh

class LatticeCache:
    def __init__(self, limit_bytes=None):
        if limit_bytes is not None and limit_bytes < 0: raise ValueError('cache size must be nonnegative')
        limit = 256_000_000 if _physical_memory_bytes() <= 8 * 1024**3 else 512_000_000
        self.limit_bytes = limit if limit_bytes is None else min(limit, limit_bytes)
        self._entries, self.size_bytes = OrderedDict(), 0

    def clear(self): self._entries.clear(); self.size_bytes = 0

    def _store(self, key, value, size):
        if key in self._entries: self.size_bytes -= self._entries.pop(key)[1]
        self._entries[key] = (value, size); self.size_bytes += size

    def build(self, request, cancel, progress):
        def stage(n): progress(n, _STAGES[n - 1]); _check_cancel(cancel)
        _check_cancel(cancel)
        cell, reason = lattice_cell_size(request.L_mm)
        if reason: raise ValueError(reason)
        widths = (request.dx, request.dy, request.dz)
        ends = tuple(np.cumsum(w * 1000.) for w in widths)
        lengths, centers = tuple(ax[-1] for ax in ends), tuple(ax - w * 500. for ax, w in zip(ends, widths))
        sig = tuple(blake2b(a, digest_size=16).digest() for a in (*widths, request.t_mm, request.delta))
        gkey = (request.topology, cell, sig, request.phase, request.detail)
        ckey = (gkey, request.result_id, request.field_name, blake2b(request.field, digest_size=16).digest())
        if (geom := self._entries.get(gkey)) is None:
            mesh = _geometry(request, cell, centers, lengths, stage, cancel)
            geom = (mesh, mesh.actual_memory_size * 1024)
        mesh, gbytes = geom
        if (color := self._entries.get(ckey)) is None:
            stage(5); values = np.empty(mesh.n_points)
            for start in range(0, mesh.n_points, 65_536):
                _check_cancel(cancel); part = slice(start, start + 65_536)
                values[part] = _sample_cells(request.field, centers, mesh.points[part].T)
            color = (values, values.nbytes)
        _check_cancel(cancel)
        output = mesh.copy(deep=False)
        output.point_data[request.field_name] = color[0]; output.set_active_scalars(request.field_name)
        retained = gbytes + color[1] <= self.limit_bytes
        if retained: self._store(ckey, *color)
        if gbytes <= self.limit_bytes: self._store(gkey, *geom)
        while self.size_bytes > self.limit_bytes:
            self.size_bytes -= self._entries.popitem(last=False)[1][1]
        return output, retained

class LatticeBuilder(QObject):
    progress = Signal(int, int, str); ready = Signal(int, object, bool)
    failed = Signal(int, str); cancelled = Signal(int); _finished = Signal(int, object, bool, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cache = LatticeCache()
        self._pool = QThreadPool(self); self._pool.setMaxThreadCount(1)
        self._generation, self._cancel = 0, None
        self._finished.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    def submit(self, request: LatticeRequest) -> int:
        self.cancel(); self._generation += 1
        gen, cancel = self._generation, Event(); self._cancel = cancel
        def run():
            try: mesh, retained = self.cache.build(request, cancel, lambda i, name: self.progress.emit(gen, i, name))
            except CancelledError: return
            except Exception as exc: self._finished.emit(gen, None, False, str(exc))
            else: self._finished.emit(gen, mesh, retained, '')
        self._pool.start(run); return gen

    @Slot(int, object, bool, str)
    def _deliver(self, generation, mesh, retained, error):
        if generation != self._generation or self._cancel is None: return
        self._cancel = None
        self.failed.emit(generation, error) if mesh is None else self.ready.emit(generation, mesh, retained)

    def cancel(self):
        if self._cancel is not None:
            self._cancel.set(); self._cancel = None; self._pool.clear(); self.cancelled.emit(self._generation)

    def close(self): self.cancel(); self._pool.waitForDone(); self.cache.clear()
