import os, time, warnings
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from weakref import WeakValueDictionary
import numpy as np
from tm1.physical_models._native_gateway import _native_geometry, _native_grid, _native_lut, _native_sigmoid
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.df_domain import TRAIN_L, TRAIN_T
from tm1.run_control.logutil import get_logger
from .tpms_calc import air_conductivity, air_density, air_viscosity
from .tpms_props import _resolve_chi_s

_log = get_logger(__name__)
_REPLACE_BLOCKED, _REPLACE_ATTEMPTS, _REPLACE_DELAY = (5, 32), 20, 0.01
def _sigmoid(x, center, width): return _native_sigmoid.values(x, center, width)
def _blend_1d(x, boundaries, values, width): return _native_sigmoid.blend(x, boundaries, values, width)
def sigmoid_field_2d(XF, YF, ctrl_inlet, ctrl_outlet, val_uniform, y_trans_in, y_trans_out, width_x=0.05, width_y=0.02):
    y_in, y_out = _native_sigmoid._scalar(y_trans_in), _native_sigmoid._scalar(y_trans_out)
    dy_in, dy_out = y_in / 3.0, y_out / 3.0
    y_bounds = [dy_in, 2 * dy_in, y_in, 1.0 - y_out, 1.0 - y_out + dy_out, 1.0 - y_out + 2 * dy_out]
    return _native_sigmoid.field(XF, YF, ctrl_inlet, ctrl_outlet, val_uniform, y_bounds, width_x, width_y)
def _path(topology, resolution, axes, directory=None):
    if directory is None: directory = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'tm1' / 'geometry'
    return Path(directory) / f'lut_{topology}_{len(axes[0])}x{len(axes[1])}_N{resolution}.npz'
def _read_table(path, topology, resolution, axes):
    try:
        with open(path, 'rb') as stream, np.load(stream, allow_pickle=False) as data:
            if (str(data['tpms_type'][0]) != topology or data['N'].tolist() != [resolution]
                    or not np.array_equal(data['L_vals'], axes[0]) or not np.array_equal(data['t_vals'], axes[1])):
                return None
            tables, shape = (data['eps_table'], data['A0_table']), tuple(len(ax) for ax in axes)
            if all(t.shape == shape and np.isrealobj(t) and np.isfinite(t).all() for t in tables): return tables
    except Exception:
        return None
    return None
def _replace_table(temporary, path, topology, resolution, axes, tables):
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(temporary, path); return
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in _REPLACE_BLOCKED: raise
            published = _read_table(path, topology, resolution, axes)
            if published is not None and all(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
                                             for a, b in zip(published, tables)):
                return
            if attempt == _REPLACE_ATTEMPTS - 1: raise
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
            stream.close(); temporary.unlink(missing_ok=True)
def _file_table(topology, resolution, axes, path, *, image, private, direct=False):
    _, descending = _native_lut._normalized_axes(axes)
    if (tables := _read_table(path, topology, resolution, axes)) is not None:
        table = _native_lut.table_value(topology, resolution, axes, tables=tables, private=private, image=image)
        if direct and not private:
            published = table.file_arrays(descending)
            file_flags = tuple(_native_lut._fast(_native_lut._normalized_values(t, descending)) for t in tables)
            if table.fast_flags != file_flags or any(a.dtype != b.dtype or a.tobytes() != b.tobytes() for a, b in zip(tables, published)):
                table.close()
                table = _native_lut.table_value(topology, resolution, axes, tables=tables, private=True, image=image)
        return table
    table = _native_lut.table_value(topology, resolution, axes, image=image)
    try:
        _write_table(path, topology, resolution, axes, table.file_arrays(descending))
        return table
    except BaseException:
        table.close(); raise
def load_default_table(topology, resolution, lengths, walls, image):
    axes = lengths, walls
    return _file_table(topology, resolution, axes, _path(topology, resolution, axes), image=image, private=False)
def _normalize_range(bounds):
    reject_boolean(bounds)
    if isinstance(bounds, np.ndarray) and bounds.ndim == 0:
        reject_boolean(bounds.item()); return bounds
    items = tuple(bounds)
    for item in items: reject_boolean(item)
    return items
def _normalize_lut_inputs(L_range=TRAIN_L, t_range=TRAIN_T, n_L=41, n_t=31, N=256):
    for v in (N, n_L, n_t): reject_boolean(v)
    return _normalize_range(L_range), _normalize_range(t_range)

class GeometryLUT:
    _public_arrays = ('L_vals', 't_vals', 'eps_table', 'A0_table')
    def __init__(self, tpms_type, L_range=TRAIN_L, t_range=TRAIN_T, n_L=41, n_t=31, N=256, cache_dir=None):
        self._open(tpms_type, L_range, t_range, n_L, n_t, N, cache_dir, prefer_memory=False, image=_native_lut.selected_image())
    def _open(self, tpms_type, L_range=TRAIN_L, t_range=TRAIN_T, n_L=41, n_t=31, N=256, cache_dir=None, *, prefer_memory, image):
        L_range, t_range = _normalize_lut_inputs(L_range=L_range, t_range=t_range, n_L=n_L, n_t=n_t, N=N)
        self.tpms_type, self.N = tpms_type, N
        axes = np.linspace(*L_range, n_L), np.linspace(*t_range, n_t)
        self._cache_path = _path(tpms_type, N, axes, cache_dir)
        table = _native_lut.table_value(tpms_type, N, axes, find_only=True, image=image) if prefer_memory and cache_dir is None else None
        self._native_lut = table or _file_table(tpms_type, N, axes, self._cache_path, image=image, private=cache_dir is not None, direct=True)
        self._descending = tuple(i for i, ax in enumerate(axes) if ax.size > 1 and ax[0] > ax[-1])
        self._array_lock = Lock()
    def _detach(self):
        if 'eps_table' in self.__dict__: return
        with self._array_lock:
            if 'eps_table' in self.__dict__: return
            held = self._native_lut
            arrays = (*(held.axis(i, i in self._descending) for i in range(2)), *held.file_arrays(self._descending))
            self.__dict__.update(zip(self._public_arrays, arrays), _native_lut=_native_lut.LUT(held.binding, *arrays))
    def __getattr__(self, name):
        if name in self._public_arrays:
            self._detach(); return self.__dict__[name]
        raise AttributeError(name)
    def __setattr__(self, name, value):
        if name in self._public_arrays: self._detach()
        object.__setattr__(self, name, value)
    def bind_tables(self):
        if 'eps_table' not in self.__dict__:
            self._detach(); return
        self._native_lut = _native_lut.LUT(self._native_lut.binding, self.L_vals, self.t_vals, self.eps_table, self.A0_table)
    def preparation_arrays(self):
        self._detach(); return self._native_lut.preparation_arrays()
    def query(self, L_arr, t_arr):
        shape = L_arr.shape
        eps, area = self._native_lut.query(L_arr.ravel(), t_arr.ravel())
        return eps.reshape(shape), area.reshape(shape)
_facades, _facade_lock = WeakValueDictionary(), Lock()
def get_geometry_lut(tpms_type, **kwargs):
    normalized = dict(kwargs)
    for name in ('N', 'n_L', 'n_t'):
        if name in normalized: reject_boolean(normalized[name])
    for name in ('L_range', 't_range'):
        if name in normalized: normalized[name] = _normalize_range(normalized[name])
    image = _native_lut.selected_image()
    key = (image.path, os.environ.get('XDG_CACHE_HOME'), tpms_type,
           tuple((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in sorted(normalized.items())))
    with _facade_lock:
        if (current := _facades.get(key)) is not None: return current
    created = GeometryLUT.__new__(GeometryLUT)
    created._open(tpms_type, **normalized, prefer_memory=True, image=image)
    with _facade_lock:
        return _facades.setdefault(key, created)
def build_continuous_arrays(x, L0, t0, y_trans_inlet, y_trans_outlet, Nx, Ny, L_domain, H_domain,
                            tpms_type, k_s, u_A, u_B, T_inA, T_inB, lut, P_in=101325.0,
                            sigmoid_width_y=0.02, sigmoid_width_x=0.05, fix_L=False, fix_t=False,
                            dx_arr=None, dy_arr=None, allow_extrap=None, fluid_type='air', P_inB=None):
    geometry = build_continuous_geometry(
        x, L0, t0, y_trans_inlet, y_trans_outlet, Nx, Ny, L_domain, H_domain, tpms_type, k_s, lut,
        sigmoid_width_y, sigmoid_width_x, fix_L, fix_t, dx_arr, dy_arr, allow_extrap)
    return _fluid_arrays_from_geometry(geometry, tpms_type, u_A, u_B, T_inA, T_inB, P_in=P_in, P_inB=P_inB, fluid_type=fluid_type)
def build_continuous_geometry(x, L0, t0, y_trans_inlet, y_trans_outlet, Nx, Ny, L_domain, H_domain,
                              tpms_type, k_s, lut, sigmoid_width_y=0.02, sigmoid_width_x=0.05,
                              fix_L=False, fix_t=False, dx_arr=None, dy_arr=None, allow_extrap=None):
    for value in (x, L0, t0): reject_boolean(value)
    ctrl = lambda off, fixed, val: (np.full((3, 3), val, dtype=np.float64) if fixed
                                    else np.array([float(x[off + 2 * k]) for k in range(9)], dtype=np.float64).reshape(3, 3))
    XF, YF = np.meshgrid(_native_grid.sigmoid_centres(Nx, L_domain, dx_arr),
                         _native_grid.sigmoid_centres(Ny, H_domain, dy_arr), indexing='ij')
    L_field = sigmoid_field_2d(XF, YF, ctrl(0, fix_L, L0), ctrl(18, fix_L, L0), L0, y_trans_inlet, y_trans_outlet, sigmoid_width_x, sigmoid_width_y)
    t_field = sigmoid_field_2d(XF, YF, ctrl(1, fix_t, t0), ctrl(19, fix_t, t0), t0, y_trans_inlet, y_trans_outlet, sigmoid_width_x, sigmoid_width_y)
    return _geometry_from_fields(L_field, t_field, tpms_type, k_s, lut, allow_extrap=allow_extrap, axis='continuous')
def _geometry_from_fields(L_field, t_field, tpms_type, k_s, lut, *, allow_extrap, axis):
    if allow_extrap is None: allow_extrap = os.environ.get('TPMSHX_ALLOW_EXTRAP', '').lower() in ('1', 'true', 'yes')
    if not allow_extrap:
        L_field, t_field = _native_sigmoid.clip(L_field, *TRAIN_L), _native_sigmoid.clip(t_field, *TRAIN_T)
    else:
        Lo, Lhi, to, thi = float(L_field.min()), float(L_field.max()), float(t_field.min()), float(t_field.max())
        if Lo < TRAIN_L[0] or Lhi > TRAIN_L[1] or to < TRAIN_T[0] or thi > TRAIN_T[1]:
            warnings.warn(f"[geometry extrap] L=[{Lo:.2f},{Lhi:.2f}]mm t=[{to:.3f},{thi:.3f}]mm "
                          f"outside fit L{TRAIN_L} / t{TRAIN_T}; geometry LUT extrapolated.", stacklevel=2)
    eps_arr, A0_arr = lut.query(L_field, t_field)
    fields = _native_geometry.lut_fields(tpms_type, eps_arr, A0_arr, k_s, chi_s=_resolve_chi_s())
    return dict(zone_id=np.zeros(L_field.shape, dtype=np.int32), eps_arr=fields['epsilon'],
                eps_f_arr=fields['epsilon_A'], K_ss_arr=fields['K_ss'], r_h_arr=fields['r_h'],
                A_0_arr=fields['A_0'], L_field=L_field, t_field=t_field, axis=axis)
def _fluid_arrays_from_geometry(geometry, tpms_type, u_A, u_B, T_inA, T_inB, *, P_in, P_inB, fluid_type):
    from .nu_correlations import nu_vec
    from tm1.physical_models._native_gateway import _native_properties
    if fluid_type != 'air':
        raise NotImplementedError(
            f"build_continuous_arrays hardcodes air properties; fluid_type={fluid_type!r} "
            "would silently use air (h_v/K_ff off 10-100x). Zoned/graded non-air support is deferred — use uniform geometry.")
    A0_arr, L_field, D_h_arr = geometry['A_0_arr'], geometry['L_field'], geometry['r_h_arr'] * 2.0
    D_h_mm, out = D_h_arr * 1000.0, dict(geometry)
    for side, u, T_in, P in (('A', u_A, T_inA, P_in), ('B', u_B, T_inB, P_in if P_inB is None else P_inB)):
        k_f, mu, rho_ref = air_conductivity(T_in), air_viscosity(T_in), air_density(T_in, P)
        Re = _native_sigmoid.clip(_native_properties.reynolds(rho_ref, u, D_h_arr, mu), 10.0, np.inf)
        Nu = nu_vec(tpms_type, Re, L_field, D_h_mm)
        _, out[f'h_v{side}_arr'], out[f'K_ff{side}_arr'] = _native_properties.inlet_transfer(Nu, k_f, D_h_arr, A0_arr, geometry['eps_f_arr'])
    return out
