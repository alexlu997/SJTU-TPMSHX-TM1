from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from tm1.physical_models._native_gateway import _native_continuous
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.df_domain import TRAIN_L as DEFAULT_L_BOUNDS, TRAIN_T as DEFAULT_T_BOUNDS

DEFAULT_N_CTRL_X, DEFAULT_N_CTRL_Y, DEFAULT_SYMMETRIC_Y = 4, 4, True
def _is_int(value) -> bool: return not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer))
def decision_dim(n_ctrl_x: int = DEFAULT_N_CTRL_X, n_ctrl_y: int = DEFAULT_N_CTRL_Y,
                 symmetric_y: bool = DEFAULT_SYMMETRIC_Y, *, n_ctrl_z: int | None = None) -> int:
    for count in (n_ctrl_x, n_ctrl_y) + (() if n_ctrl_z is None else (n_ctrl_z,)):
        if not _is_int(count) or count < 1: raise ValueError('Need integer control counts >=1 per axis')
    My_eff = (n_ctrl_y + 1) // 2 if symmetric_y else n_ctrl_y
    return 2 * n_ctrl_x * My_eff * (1 if n_ctrl_z is None else n_ctrl_z)
def decision_bounds(n_ctrl_x: int = DEFAULT_N_CTRL_X, n_ctrl_y: int = DEFAULT_N_CTRL_Y,
                    symmetric_y: bool = DEFAULT_SYMMETRIC_Y, L_bounds: Tuple[float, float] = DEFAULT_L_BOUNDS,
                    t_bounds: Tuple[float, float] = DEFAULT_T_BOUNDS,
                    *, n_ctrl_z: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    n = decision_dim(n_ctrl_x, n_ctrl_y, symmetric_y, n_ctrl_z=n_ctrl_z) // 2
    reject_boolean(L_bounds); reject_boolean(t_bounds)
    return (np.concatenate([np.full(n, L_bounds[0]), np.full(n, t_bounds[0])]),
            np.concatenate([np.full(n, L_bounds[1]), np.full(n, t_bounds[1])]))
def decode_decision_vector(x: np.ndarray, n_ctrl_x: int = DEFAULT_N_CTRL_X, n_ctrl_y: int = DEFAULT_N_CTRL_Y,
                           symmetric_y: bool = DEFAULT_SYMMETRIC_Y,
                           *, n_ctrl_z: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(reject_boolean(x), dtype=np.float64)
    if x.ndim != 1 or not np.all(np.isfinite(x)): raise ValueError('decision vector must be one-dimensional and finite')
    My_eff = (n_ctrl_y + 1) // 2 if symmetric_y else n_ctrl_y
    n_per_field = decision_dim(n_ctrl_x, n_ctrl_y, symmetric_y, n_ctrl_z=n_ctrl_z) // 2
    if x.size != 2 * n_per_field:
        raise ValueError(f"decision vector length {x.size} != expected {2 * n_per_field} "
                         f"for layout n_ctrl=({n_ctrl_x},{n_ctrl_y}) symmetric_y={symmetric_y}")
    shape = (n_ctrl_x, My_eff) + (() if n_ctrl_z is None else (n_ctrl_z,))
    L_half, t_half = x[:n_per_field].reshape(shape), x[n_per_field:].reshape(shape)
    if not symmetric_y: return L_half, t_half
    skip = n_ctrl_y % 2
    return (np.concatenate([L_half, L_half[:, ::-1][:, skip:]], axis=1),
            np.concatenate([t_half, t_half[:, ::-1][:, skip:]], axis=1))
def encode_decision_vector(L_ctrl: np.ndarray, t_ctrl: np.ndarray, symmetric_y: bool = DEFAULT_SYMMETRIC_Y,
                           *, n_ctrl_z: int | None = None) -> np.ndarray:
    L_ctrl, t_ctrl = np.asarray(reject_boolean(L_ctrl), dtype=np.float64), np.asarray(reject_boolean(t_ctrl), dtype=np.float64)
    if L_ctrl.ndim not in (2, 3) or L_ctrl.shape != t_ctrl.shape or not (np.all(np.isfinite(L_ctrl)) and np.all(np.isfinite(t_ctrl))):
        raise ValueError('L/t controls must be finite, matching two- or three-dimensional grids')
    if n_ctrl_z is not None and (L_ctrl.ndim != 3 or L_ctrl.shape[2] != n_ctrl_z):
        raise ValueError('n_ctrl_z does not match the control grid')
    decision_dim(*L_ctrl.shape[:2], symmetric_y,
                 n_ctrl_z=n_ctrl_z if n_ctrl_z is not None else (L_ctrl.shape[2] if L_ctrl.ndim == 3 else None))
    if symmetric_y:
        My_eff = (L_ctrl.shape[1] + 1) // 2
        return np.concatenate([L_ctrl[:, :My_eff].ravel(), t_ctrl[:, :My_eff].ravel()])
    return np.concatenate([L_ctrl.ravel(), t_ctrl.ravel()])
def _cell_centres(count, length, widths):
    if not _is_int(count) or count < 1: raise ValueError('grid counts must be positive integers')
    reject_boolean(length)
    from tm1.physical_models._native_gateway import continuous_centres
    if widths is None: return continuous_centres(count, length, None)
    widths = np.asarray(reject_boolean(widths), dtype=np.float64)
    if widths.shape != (count,) or not np.all(np.isfinite(widths) & (widths > 0)) or not np.isclose(widths.sum(), length, rtol=1e-12, atol=0.):
        raise ValueError('cell widths must be finite, positive and cover the field domain')
    return continuous_centres(count, length, widths)
def control_axis(count, length): return np.array([length / 2.]) if count == 1 else np.linspace(0., length, count)

@dataclass
class ContinuousFieldConfig:
    ctrl_x: np.ndarray; ctrl_y: np.ndarray; L_ctrl: np.ndarray; t_ctrl: np.ndarray
    tpms_type: str; k_s: float; L_domain: float; H_domain: float
    spline_order: int = 3; L_bounds: Tuple[float, float] = DEFAULT_L_BOUNDS
    t_bounds: Tuple[float, float] = DEFAULT_T_BOUNDS
    ctrl_z: np.ndarray | None = None; Lz_domain: float | None = None
    def __post_init__(self):
        for v in (self.ctrl_x, self.ctrl_y, self.L_ctrl, self.t_ctrl, self.ctrl_z, self.L_domain,
                  self.H_domain, self.Lz_domain, self.L_bounds, self.t_bounds): reject_boolean(v)
        for attr in ('ctrl_x', 'ctrl_y', 'L_ctrl', 't_ctrl'):
            setattr(self, attr, np.array(getattr(self, attr), dtype=np.float64, copy=True))
        if (self.ctrl_z is None) != (self.Lz_domain is None): raise ValueError('ctrl_z and Lz_domain must be supplied together')
        if not _is_int(self.spline_order) or self.spline_order not in (1, 2, 3): raise ValueError('spline_order must be 1, 2 or 3')
        axes = [(self.ctrl_x, self.L_domain), (self.ctrl_y, self.H_domain)]
        if self.ctrl_z is not None:
            self.ctrl_z = np.array(self.ctrl_z, dtype=np.float64, copy=True)
            axes.append((self.ctrl_z, self.Lz_domain))
        for nodes, length in axes:
            if not np.isfinite(length) or length <= 0: raise ValueError('field domain lengths must be finite and positive')
            if (nodes.ndim != 1 or nodes.size < 1 or not np.all(np.isfinite(nodes)) or not np.all(np.diff(nodes) > 0)
                    or (nodes[0] != length / 2. if nodes.size == 1 else nodes[0] != 0.0 or nodes[-1] != length)):
                raise ValueError('control axes must increase across the domain, or use its midpoint for one control')
        shape = tuple(nodes.size for nodes, _ in axes)
        for values in (self.L_ctrl, self.t_ctrl):
            if values.shape != shape or not np.all(np.isfinite(values)): raise ValueError(f'L/t controls must be finite arrays of shape {shape}')
        for bounds in (self.L_bounds, self.t_bounds):
            if len(bounds) != 2 or not np.all(np.isfinite(bounds)) or not 0 < bounds[0] <= bounds[1]:
                raise ValueError('L/t bounds must be finite, positive and ordered')
        if self.ctrl_z is None and min(self.ctrl_x.size, self.ctrl_y.size) > 1:
            kx, ky = min(self.spline_order, self.ctrl_x.size - 1), min(self.spline_order, self.ctrl_y.size - 1)
            self._L_spline = _native_continuous.XYFit(self.ctrl_x, self.ctrl_y, self.L_ctrl, kx, ky)
            self._t_spline = _native_continuous.XYFit(self.ctrl_x, self.ctrl_y, self.t_ctrl, kx, ky)
    def evaluate_grid(self, Nx: int, Ny: int, dx_arr: Optional[np.ndarray] = None,
                      dy_arr: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        if self.ctrl_z is not None: raise ValueError('use evaluate_volume for a three-dimensional control field')
        return self.evaluate_axes(_cell_centres(Nx, self.L_domain, dx_arr), _cell_centres(Ny, self.H_domain, dy_arr))
    def evaluate_volume(self, Nx: int, Ny: int, Nz: int, dx_arr: Optional[np.ndarray] = None,
                        dy_arr: Optional[np.ndarray] = None,
                        dz_arr: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        if self.ctrl_z is None: raise ValueError('evaluate_volume requires ctrl_z and Lz_domain')
        return self.evaluate_axes(_cell_centres(Nx, self.L_domain, dx_arr),
                                  _cell_centres(Ny, self.H_domain, dy_arr), _cell_centres(Nz, self.Lz_domain, dz_arr))
    def evaluate_axes(self, *coordinates):
        nodes = (self.ctrl_x, self.ctrl_y) + (() if self.ctrl_z is None else (self.ctrl_z,))
        lengths = (self.L_domain, self.H_domain) + (() if self.ctrl_z is None else (self.Lz_domain,))
        if len(coordinates) != len(nodes): raise ValueError('sampling axes must match the field dimension')
        coordinates = tuple(np.asarray(reject_boolean(pts), dtype=float) for pts in coordinates)
        for pts, length in zip(coordinates, lengths):
            if (pts.ndim != 1 or not pts.size or not np.all(np.isfinite(pts))
                    or np.any(np.diff(pts) <= 0) or pts[0] < 0 or pts[-1] > length):
                raise ValueError('sampling axes must be finite, increasing and inside the field domain')
        use_xy = self.ctrl_z is None and min(self.ctrl_x.size, self.ctrl_y.size) > 1
        return tuple(
            getattr(self, name).sample(vals, coordinates, bounds) if use_xy
            else _native_continuous.tensor_sample(nodes, vals, self.spline_order, coordinates, bounds)
            for vals, bounds, name in ((self.L_ctrl, self.L_bounds, '_L_spline'), (self.t_ctrl, self.t_bounds, '_t_spline')))
def from_decision_vector(x: np.ndarray, tpms_type: str, k_s: float, L_domain: float, H_domain: float,
                         n_ctrl_x: int = DEFAULT_N_CTRL_X, n_ctrl_y: int = DEFAULT_N_CTRL_Y,
                         symmetric_y: bool = DEFAULT_SYMMETRIC_Y, spline_order: int = 3,
                         L_bounds: Tuple[float, float] = DEFAULT_L_BOUNDS,
                         t_bounds: Tuple[float, float] = DEFAULT_T_BOUNDS,
                         *, Lz_domain: float | None = None, n_ctrl_z: int | None = None) -> ContinuousFieldConfig:
    if (n_ctrl_z is None) != (Lz_domain is None): raise ValueError('n_ctrl_z and Lz_domain must be supplied together')
    L_ctrl, t_ctrl = decode_decision_vector(x, n_ctrl_x, n_ctrl_y, symmetric_y, n_ctrl_z=n_ctrl_z)
    return ContinuousFieldConfig(
        ctrl_x=control_axis(n_ctrl_x, L_domain), ctrl_y=control_axis(n_ctrl_y, H_domain),
        L_ctrl=L_ctrl, t_ctrl=t_ctrl, tpms_type=tpms_type, k_s=k_s, L_domain=L_domain, H_domain=H_domain,
        spline_order=spline_order, L_bounds=L_bounds, t_bounds=t_bounds,
        ctrl_z=None if n_ctrl_z is None else control_axis(n_ctrl_z, Lz_domain), Lz_domain=Lz_domain)
def uniform_field(L_mm: float, t_mm: float, tpms_type: str, k_s: float, L_domain: float, H_domain: float,
                  n_ctrl_x: int = DEFAULT_N_CTRL_X, n_ctrl_y: int = DEFAULT_N_CTRL_Y) -> ContinuousFieldConfig:
    return ContinuousFieldConfig(
        ctrl_x=control_axis(n_ctrl_x, L_domain), ctrl_y=control_axis(n_ctrl_y, H_domain),
        L_ctrl=np.full((n_ctrl_x, n_ctrl_y), reject_boolean(L_mm), dtype=np.float64),
        t_ctrl=np.full((n_ctrl_x, n_ctrl_y), reject_boolean(t_mm), dtype=np.float64),
        tpms_type=tpms_type, k_s=k_s, L_domain=L_domain, H_domain=H_domain)
