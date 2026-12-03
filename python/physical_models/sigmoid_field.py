"""
sigmoid_field.py — Continuous L(x,y) and t(x,y) fields via Sigmoid interpolation

Replaces discrete zone assignment with smooth parameter fields.
Control points from the 3×3 inlet/outlet zones + uniform zone are
interpolated using sequential sigmoid paint-over blending.

Includes a precomputed geometry lookup table (LUT) for fast per-cell
evaluation of epsilon(L,t) and A_0(L,t).
"""

import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from weakref import WeakValueDictionary

import numpy as np
from tm1.cpp_interface import _native_lut

from tm1.cpp_interface import _native_geometry, _native_grid, _native_sigmoid
from tm1.data_types.numeric_inputs import reject_boolean
from .tpms_props import _resolve_chi_s
from .tpms_calc import (air_density, air_viscosity, air_conductivity)
from tm1.model_configs.df_domain import TRAIN_L, TRAIN_T

from tm1.run_control.logutil import get_logger

_log = get_logger(__name__)


# ── Sigmoid basis ────────────────────────────────────────────

def _sigmoid(x, center, width):
    """Call the native float64 sigmoid."""
    return _native_sigmoid.values(x, center, width)


def _blend_1d(x, boundaries, values, width):
    """Sequential paint-over sigmoid blend along 1D axis.

    boundaries: N-1 transition points between N regions
    values: list of N value arrays (same shape as x)
    """
    return _native_sigmoid.blend(x, boundaries, values, width)


# ── 2D Sigmoid field construction ────────────────────────────

def sigmoid_field_2d(XF, YF,
                     ctrl_inlet, ctrl_outlet, val_uniform,
                     y_trans_in, y_trans_out,
                     width_x=0.05, width_y=0.02):
    """Build a smooth 2D field from zone control point values.

    Parameters
    ----------
    XF, YF : 2D arrays (Nx, Ny) — fractional cell centre coordinates [0,1]
    ctrl_inlet : (3, 3) array — values at inlet zone control points [row][col]
                 row 0 = bottom (y=0), col 0 = left (x=0)
    ctrl_outlet : (3, 3) array — values at outlet zone control points
    val_uniform : scalar — uniform zone value
    y_trans_in, y_trans_out : float — fractional transition region sizes
    width_x, width_y : float — sigmoid transition widths

    Returns
    -------
    field : 2D array (Nx, Ny) — smoothly interpolated values
    """
    y_in = _native_sigmoid._scalar(y_trans_in)
    y_out = _native_sigmoid._scalar(y_trans_out)
    dy_in = y_in / 3.0
    dy_out = y_out / 3.0
    y_bounds = [
        dy_in,                          # inlet row 0 → row 1
        2 * dy_in,                      # inlet row 1 → row 2
        y_in,                           # inlet → uniform
        1.0 - y_out,                    # uniform → outlet
        1.0 - y_out + dy_out,           # outlet row 0 → row 1
        1.0 - y_out + 2 * dy_out,       # outlet row 1 → row 2
    ]

    return _native_sigmoid.field(XF, YF, ctrl_inlet, ctrl_outlet, val_uniform,
                                 y_bounds, width_x, width_y)


# ── Geometry Lookup Table ────────────────────────────────────

def _path(topology, resolution, axes, directory=None):
    if directory is None:
        directory = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'tm1' / 'geometry'
    return Path(directory) / f'lut_{topology}_{len(axes[0])}x{len(axes[1])}_N{resolution}.npz'


def _read_table(path, topology, resolution, axes):
    try:
        # Own the file handle so that it closes before return, also for a corrupt NPZ.
        # On Windows, an open handle blocks the replace of the published file.
        with open(path, 'rb') as stream, np.load(stream, allow_pickle=False) as data:
            if (str(data['tpms_type'][0]) != topology or data['N'].tolist() != [resolution]
                    or not np.array_equal(data['L_vals'], axes[0])
                    or not np.array_equal(data['t_vals'], axes[1])):
                return None
            tables = (data['eps_table'], data['A0_table'])
            shape = tuple(len(axis) for axis in axes)
            if all(t.shape == shape and np.isrealobj(t) and np.isfinite(t).all() for t in tables):
                return tables
    except Exception:
        # A missing, stale or corrupt NPZ can be replaced by a complete native table.
        return None
    return None


# Windows renames onto an existing file only when no other handle holds it without delete
# sharing. A concurrent publisher's rename or a reader's open handle makes the replace fail
# with ERROR_ACCESS_DENIED (5) or ERROR_SHARING_VIOLATION (32). These handles are short.
# POSIX rename has no such lock, so these error codes do not occur there.
_REPLACE_BLOCKED = (5, 32)
_REPLACE_ATTEMPTS = 20
_REPLACE_DELAY = 0.01


def _replace_table(temporary, path, topology, resolution, axes, tables):
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in _REPLACE_BLOCKED:
                raise
            published = _read_table(path, topology, resolution, axes)
            if published is not None and all(
                    a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
                    for a, b in zip(published, tables)):
                # The target already holds the requested complete table, with the same types and bytes.
                return
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(_REPLACE_DELAY)


def _write_table(path, topology, resolution, axes, tables):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, L_vals=axes[0], t_vals=axes[1], eps_table=tables[0],
                                A0_table=tables[1], tpms_type=[topology], N=[resolution])
            stream.close()
            if _read_table(temporary, topology, resolution, axes) is None:
                raise ValueError('invalid geometry table in temporary NPZ')
            _replace_table(temporary, path, topology, resolution, axes, tables)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def _file_table(topology, resolution, axes, path, *, image, private, direct=False):
    _, descending = _native_lut._normalized_axes(axes)
    tables = _read_table(path, topology, resolution, axes)
    if tables is not None:
        table = _native_lut.table_value(topology, resolution, axes, tables=tables, private=private, image=image)
        if direct and not private:
            published = table.file_arrays(descending)
            file_flags = tuple(_native_lut._fast(_native_lut._normalized_values(t, descending)) for t in tables)
            if (table.fast_flags != file_flags or
                    any(a.dtype != b.dtype or a.tobytes() != b.tobytes() for a, b in zip(tables, published))):
                table.close()
                table = _native_lut.table_value(topology, resolution, axes, tables=tables, private=True, image=image)
        return table
    table = _native_lut.table_value(topology, resolution, axes, image=image)
    try:
        tables = table.file_arrays(descending)
        _write_table(path, topology, resolution, axes, tables)
        return table
    except BaseException:
        table.close()
        raise


def load_default_table(topology, resolution, lengths, walls, image):
    """Load the default NPZ after preparation reaches its first table miss."""
    axes = lengths, walls
    return _file_table(topology, resolution, axes, _path(topology, resolution, axes), image=image, private=False)


def _normalize_range(bounds):
    reject_boolean(bounds)
    if isinstance(bounds, np.ndarray) and bounds.ndim == 0:
        reject_boolean(bounds.item())
        return bounds
    items = tuple(bounds)
    for item in items:
        reject_boolean(item)
    return items


def _normalize_lut_inputs(L_range=TRAIN_L, t_range=TRAIN_T, n_L=41, n_t=31, N=256):
    reject_boolean(N)
    reject_boolean(n_L)
    reject_boolean(n_t)
    return _normalize_range(L_range), _normalize_range(t_range)


class GeometryLUT:
    """Interpolate porosity and area density on the selected cell and wall axes."""

    def __init__(self, tpms_type, L_range=TRAIN_L, t_range=TRAIN_T,
                 n_L=41, n_t=31, N=256, cache_dir=None):
        self._open(tpms_type, L_range, t_range, n_L, n_t, N, cache_dir, prefer_memory=False, image=_native_lut.selected_image())

    def _open(self, tpms_type, L_range=TRAIN_L, t_range=TRAIN_T, n_L=41, n_t=31, N=256,
              cache_dir=None, *, prefer_memory, image):
        L_range, t_range = _normalize_lut_inputs(L_range=L_range, t_range=t_range, n_L=n_L, n_t=n_t, N=N)
        self.tpms_type, self.N = tpms_type, N
        axes = np.linspace(*L_range, n_L), np.linspace(*t_range, n_t)
        self._cache_path = _path(tpms_type, N, axes, cache_dir)
        table = _native_lut.table_value(tpms_type, N, axes, find_only=True, image=image) if prefer_memory and cache_dir is None else None
        self._native_lut = table or _file_table(tpms_type, N, axes, self._cache_path,
                                               image=image, private=cache_dir is not None, direct=True)
        self._descending = tuple(i for i, axis in enumerate(axes) if axis.size > 1 and axis[0] > axis[-1])
        self._array_lock = Lock()

    _public_arrays = ('L_vals', 't_vals', 'eps_table', 'A0_table')

    def _detach(self):
        if 'eps_table' in self.__dict__:
            return
        with self._array_lock:
            if 'eps_table' in self.__dict__:
                return
            held = self._native_lut
            axes = [held.axis(i, i in self._descending) for i in range(2)]
            arrays = (*axes, *held.file_arrays(self._descending))
            private = _native_lut.LUT(held.binding, *arrays)
            self.__dict__.update(zip(self._public_arrays, arrays), _native_lut=private)

    def __getattr__(self, name):
        if name in self._public_arrays:
            self._detach()
            return self.__dict__[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in self._public_arrays:
            self._detach()
        object.__setattr__(self, name, value)

    def bind_tables(self):
        """Capture the current private axes and values for interpolation."""
        if 'eps_table' not in self.__dict__:
            self._detach()
            return
        self._native_lut = _native_lut.LUT(self._native_lut.binding, self.L_vals, self.t_vals, self.eps_table, self.A0_table)

    def preparation_arrays(self):
        self._detach()
        return self._native_lut.preparation_arrays()

    def query(self, L_arr, t_arr):
        """Return the porosity and area density with the shape of the cell lengths."""
        shape = L_arr.shape
        epsilon, area = self._native_lut.query(L_arr.ravel(), t_arr.ravel())
        return epsilon.reshape(shape), area.reshape(shape)


_facades = WeakValueDictionary()
_facade_lock = Lock()


def get_geometry_lut(tpms_type, **kwargs):
    """Reuse a live facade for the same image, directory and arguments."""
    normalized = dict(kwargs)
    for name in ('N', 'n_L', 'n_t'):
        if name in normalized:
            reject_boolean(normalized[name])
    for name in ('L_range', 't_range'):
        if name in normalized:
            normalized[name] = _normalize_range(normalized[name])
    image = _native_lut.selected_image()
    key = (image.path, os.environ.get('XDG_CACHE_HOME'), tpms_type, tuple(
        (k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in sorted(normalized.items())))
    with _facade_lock:
        current = _facades.get(key)
    if current is not None:
        return current
    created = GeometryLUT.__new__(GeometryLUT)
    created._open(tpms_type, **normalized, prefer_memory=True, image=image)
    with _facade_lock:
        return _facades.setdefault(key, created)


# ── Main entry point ─────────────────────────────────────────

def build_continuous_arrays(x, L0, t0, y_trans_inlet, y_trans_outlet,
                            Nx, Ny, L_domain, H_domain,
                            tpms_type, k_s,
                            u_A, u_B, T_inA, T_inB,
                            lut, P_in=101325.0,
                            sigmoid_width_y=0.02, sigmoid_width_x=0.05,
                            fix_L=False, fix_t=False,
                            dx_arr=None, dy_arr=None,
                            allow_extrap=None, fluid_type='air', P_inB=None):
    """Build per-cell property arrays from sigmoid-interpolated L(x,y), t(x,y).

    AIR-ONLY: this builder hardcodes air ρ/μ/k/Nu (it predates the fluid
    registry). Guarded — a non-air fluid_type raises rather than silently
    using air properties (which would put h_v/K_ff off by 10-100×). Zoned/
    graded sCO2/water support is a deferred item; use uniform geometry for
    non-air fluids (the uniform path is per-fluid correct).

    Parameters
    ----------
    x : (36,) array — decision variables [L1,t1,...,L18,t18]
    L0, t0 : uniform zone parameters [mm]
    lut : GeometryLUT instance
    fix_L : if True, all L values fixed to L0 (optimize t only)
    fix_t : if True, all t values fixed to t0 (optimize L only)

    Returns
    -------
    dict with same keys as ZoneConfig.build_grid_arrays(), plus L_field, t_field
    """
    geometry = build_continuous_geometry(
        x, L0, t0, y_trans_inlet, y_trans_outlet, Nx, Ny, L_domain, H_domain,
        tpms_type, k_s, lut, sigmoid_width_y, sigmoid_width_x, fix_L, fix_t,
        dx_arr, dy_arr, allow_extrap)
    return _fluid_arrays_from_geometry(geometry, tpms_type, u_A, u_B, T_inA, T_inB,
                                      P_in=P_in, P_inB=P_inB, fluid_type=fluid_type)


def build_continuous_geometry(x, L0, t0, y_trans_inlet, y_trans_outlet,
                              Nx, Ny, L_domain, H_domain, tpms_type, k_s, lut,
                              sigmoid_width_y=0.02, sigmoid_width_x=0.05,
                              fix_L=False, fix_t=False, dx_arr=None, dy_arr=None,
                              allow_extrap=None):
    """Sample sigmoid geometry through the same LUT and clipping policy."""
    for value in (x, L0, t0):
        reject_boolean(value)
    # 1. Extract control point arrays from decision variables
    ctrl_L_in = np.empty((3, 3))
    ctrl_t_in = np.empty((3, 3))
    ctrl_L_out = np.empty((3, 3))
    ctrl_t_out = np.empty((3, 3))
    for iy in range(3):
        for ix in range(3):
            idx_in = (iy * 3 + ix) * 2
            idx_out = 18 + (iy * 3 + ix) * 2
            ctrl_L_in[iy, ix] = L0 if fix_L else float(x[idx_in])
            ctrl_t_in[iy, ix] = t0 if fix_t else float(x[idx_in + 1])
            ctrl_L_out[iy, ix] = L0 if fix_L else float(x[idx_out])
            ctrl_t_out[iy, ix] = t0 if fix_t else float(x[idx_out + 1])

    # Normalize width arrays to float64 fractional cell centres.
    x_frac = _native_grid.sigmoid_centres(Nx, L_domain, dx_arr)
    y_frac = _native_grid.sigmoid_centres(Ny, H_domain, dy_arr)
    XF, YF = np.meshgrid(x_frac, y_frac, indexing='ij')  # (Nx, Ny)

    # 3. Sigmoid-interpolate L and t fields
    L_field = sigmoid_field_2d(XF, YF, ctrl_L_in, ctrl_L_out, L0,
                               y_trans_inlet, y_trans_outlet,
                               sigmoid_width_x, sigmoid_width_y)
    t_field = sigmoid_field_2d(XF, YF, ctrl_t_in, ctrl_t_out, t0,
                               y_trans_inlet, y_trans_outlet,
                               sigmoid_width_x, sigmoid_width_y)

    return _geometry_from_fields(L_field, t_field, tpms_type, k_s, lut,
                                 allow_extrap=allow_extrap, axis='continuous')


def _geometry_from_fields(L_field, t_field, tpms_type, k_s, lut, *, allow_extrap, axis):
    # Clip to fit range — bypassed under allow_extrap so user can sweep
    # outside the current CFD geometry grid.
    # Env var TPMSHX_ALLOW_EXTRAP=1 also triggers bypass for non-UI callers.
    if allow_extrap is None:
        import os as _os_ax
        allow_extrap = _os_ax.environ.get(
            'TPMSHX_ALLOW_EXTRAP', '').lower() in ('1', 'true', 'yes')
    if not allow_extrap:
        L_field = _native_sigmoid.clip(L_field, *TRAIN_L)
        t_field = _native_sigmoid.clip(t_field, *TRAIN_T)
    else:
        Lo, Lhi = float(L_field.min()), float(L_field.max())
        to, thi = float(t_field.min()), float(t_field.max())
        if Lo < TRAIN_L[0] or Lhi > TRAIN_L[1] or to < TRAIN_T[0] or thi > TRAIN_T[1]:
            import warnings as _w_ax
            _w_ax.warn(
                f"[geometry extrap] L=[{Lo:.2f},{Lhi:.2f}]mm "
                f"t=[{to:.3f},{thi:.3f}]mm outside fit "
                f"L{TRAIN_L} / t{TRAIN_T}; geometry LUT extrapolated.",
                stacklevel=2)

    # 4. Query LUT for epsilon and A_0
    eps_arr, A0_arr = lut.query(L_field, t_field)
    fields = _native_geometry.lut_fields(
        tpms_type, eps_arr, A0_arr, k_s, chi_s=_resolve_chi_s())
    return {
        'zone_id': np.zeros(L_field.shape, dtype=np.int32),
        'eps_arr': fields['epsilon'],
        'eps_f_arr': fields['epsilon_A'],
        'K_ss_arr': fields['K_ss'],
        'r_h_arr': fields['r_h'],
        'A_0_arr': fields['A_0'],
        'L_field': L_field,
        't_field': t_field,
        'axis': axis,
    }


def _fluid_arrays_from_geometry(geometry, tpms_type, u_A, u_B, T_inA, T_inB, *,
                                P_in, P_inB, fluid_type):
    from .nu_correlations import nu_vec
    from tm1.cpp_interface import _native_properties

    # 5. Compute fluid properties (vectorized) — AIR ONLY (guarded above-call by
    # _check_zoned_fluid_support; this is the in-builder backstop so no caller
    # can silently get air props for a non-air fluid).
    if fluid_type != 'air':
        raise NotImplementedError(
            f"build_continuous_arrays hardcodes air properties; fluid_type="
            f"{fluid_type!r} would silently use air (h_v/K_ff off 10-100x). "
            "Zoned/graded non-air support is deferred — use uniform geometry.")
    A0_arr = geometry['A_0_arr']
    L_field, D_h_arr = geometry['L_field'], geometry['r_h_arr'] * 2.0
    k_fA = air_conductivity(T_inA)
    mu_A = air_viscosity(T_inA)
    rho_ref_A = air_density(T_inA, P_in)  # FIX (2026-06-24 audit): use actual P_in, not P_atm — Re scales with rho(P), matching tpms_calc.compute
    k_fB = air_conductivity(T_inB)
    mu_B = air_viscosity(T_inB)
    rho_ref_B = air_density(T_inB, P_in if P_inB is None else P_inB)

    # Reynolds (D_h convention, confirmed 2026-04-22)
    Re_A = _native_sigmoid.clip(_native_properties.reynolds(rho_ref_A, u_A, D_h_arr, mu_A), 10.0, np.inf)
    Re_B = _native_sigmoid.clip(_native_properties.reynolds(rho_ref_B, u_B, D_h_arr, mu_B), 10.0, np.inf)

    D_h_mm = D_h_arr * 1000.0
    Nu_A = nu_vec(tpms_type, Re_A, L_field, D_h_mm)
    Nu_B = nu_vec(tpms_type, Re_B, L_field, D_h_mm)

    _, h_vA_arr, K_ffA_arr = _native_properties.inlet_transfer(
        Nu_A, k_fA, D_h_arr, A0_arr, geometry['eps_f_arr'])
    _, h_vB_arr, K_ffB_arr = _native_properties.inlet_transfer(
        Nu_B, k_fB, D_h_arr, A0_arr, geometry['eps_f_arr'])
    return {
        **geometry,
        'K_ffA_arr': K_ffA_arr,
        'K_ffB_arr': K_ffB_arr,
        'h_vA_arr': h_vA_arr,
        'h_vB_arr': h_vB_arr,
    }
