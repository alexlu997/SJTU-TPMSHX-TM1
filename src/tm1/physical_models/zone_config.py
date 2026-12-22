from dataclasses import dataclass, field
from typing import List
import numpy as np
from tm1.physical_models._native_gateway import _native_geometry, _native_zones
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.physical_models import tpms_calc
from tm1.run_control.logutil import format_zone_report as format_zone_report, get_logger

_log = get_logger(__name__)
def _geometry_fields(zone_id, cells, tpms_type, k_s):
    values = [tpms_calc.geometry(tpms_type, cell, wall, k_s) for cell, wall in cells]
    return {
        'zone_id': zone_id,
        **{k: np.asarray([v[p] for v in values], dtype=np.float64)[zone_id]
           for k, p in (('eps_arr', 'epsilon'), ('eps_f_arr', 'epsilon_A'), ('K_ss_arr', 'K_ss'), ('A_0_arr', 'A_0'))},
        'r_h_arr': _native_geometry.hydraulic_radius([v['D_h'] for v in values])[zone_id],
        **{k: np.asarray([pair[i] for pair in cells], dtype=np.float64)[zone_id] for i, k in enumerate(('L_field', 't_field'))},
    }
def _attach_fluid_arrays(arrays, side_props):
    from tm1.physical_models._native_gateway import volumetric_transfer
    zone_id = arrays['zone_id']
    for side, props_list in side_props:
        arrays[f'K_ff{side}_arr'] = np.asarray([p['K_ff'] for p in props_list], dtype=np.float64)[zone_id]
        arrays[f'h_v{side}_arr'] = np.asarray([volumetric_transfer(p['H_sf'], p['A_0']) for p in props_list], dtype=np.float64)[zone_id]
    return arrays

@dataclass
class Zone:
    name: str; y_frac_start: float; y_frac_end: float; L_mm: float; t_mm: float
    props_A: dict = field(default_factory=dict); props_B: dict = field(default_factory=dict)

@dataclass
class ZoneConfig:
    zones: List[Zone]; tpms_type: str; k_s: float
    def validate(self):
        if not self.zones: raise ValueError("At least one zone is required")
        for z in self.zones:
            reject_boolean((z.y_frac_start, z.y_frac_end, z.L_mm, z.t_mm))
            if not (np.isfinite(z.y_frac_start) and np.isfinite(z.y_frac_end)):
                raise ValueError(f"Zone '{z.name}': endpoints must be finite")
        zs = sorted(self.zones, key=lambda z: z.y_frac_start)
        if abs(zs[0].y_frac_start) > 1e-9: raise ValueError(f"First zone must start at 0, got {zs[0].y_frac_start}")
        if abs(zs[-1].y_frac_end - 1.0) > 1e-9: raise ValueError(f"Last zone must end at 1.0, got {zs[-1].y_frac_end}")
        for prev, nxt in zip(zs, zs[1:]):
            if abs(prev.y_frac_end - nxt.y_frac_start) > 1e-9:
                raise ValueError(f"Gap/overlap between zone '{prev.name}' (end={prev.y_frac_end}) and '{nxt.name}' (start={nxt.y_frac_start})")
        for z in zs:
            if z.y_frac_end <= z.y_frac_start: raise ValueError(f"Zone '{z.name}': end <= start")
            if not (1.0 <= z.L_mm <= 20.0): raise ValueError(f"Zone '{z.name}': L_mm={z.L_mm} outside [1, 20]")
            if not (0.1 <= z.t_mm <= 2.0): raise ValueError(f"Zone '{z.name}': t_mm={z.t_mm} outside [0.1, 2.0]")
        self.zones = zs
    def compute_properties(self, u_A: float, u_B: float, T_inA: float, T_inB: float,
                           P_in: float = 101325.0, *, P_inB: float | None = None):
        self.validate()
        P_inB = P_in if P_inB is None else P_inB
        for z in self.zones:
            z.props_A = tpms_calc.compute(self.tpms_type, z.L_mm, z.t_mm, u_A, T_inA, P_in, self.k_s)
            z.props_B = tpms_calc.compute(self.tpms_type, z.L_mm, z.t_mm, u_B, T_inB, P_inB, self.k_s)
    def build_structured_arrays(self, Nx: int, Ny: int, H: float, axis: str = 'y', *, dx_arr=None, dy_arr=None) -> dict:
        if not self.zones or not self.zones[0].props_A: raise RuntimeError("Call compute_properties() before building arrays.")
        arrays = self.build_structured_geometry(Nx, Ny, H, axis, dx_arr=dx_arr, dy_arr=dy_arr)
        _attach_fluid_arrays(arrays, [(s, [getattr(z, 'props_' + s) for z in self.zones]) for s in ('A', 'B')])
        arrays['zone_params'] = [
            dict(name=z.name, y_frac_start=z.y_frac_start, y_frac_end=z.y_frac_end, L_mm=z.L_mm, t_mm=z.t_mm,
                 epsilon=z.props_A['epsilon'], D_h=z.props_A['D_h'],
                 r_h=_native_geometry.hydraulic_radius(z.props_A['D_h'])[()],
                 A_0=z.props_A['A_0'], mu=z.props_A['mu'], rho=z.props_A['rho']) for z in self.zones]
        from .grid_schema import validate_grid_arrays
        return validate_grid_arrays(arrays, Nx, Ny, where='ZoneConfig.build_structured_arrays')
    def build_structured_geometry(self, Nx: int, Ny: int, H: float, axis: str = 'y', *, dx_arr=None, dy_arr=None) -> dict:
        if axis not in ('x', 'y'): raise ValueError(f'Zone axis must be x or y, got {axis!r}')
        self.validate()
        zone_id = _native_zones.assign(0, Nx, Ny, [(z.y_frac_start, z.y_frac_end, 0., 0.) for z in self.zones],
                                       axis=1 if axis == 'y' else 0, domain=H, dx=dx_arr, dy=dy_arr)
        return {**_geometry_fields(zone_id, [(z.L_mm, z.t_mm) for z in self.zones], self.tpms_type, self.k_s), 'axis': axis}
    @staticmethod
    def build_grid_arrays(Nx, Ny, grid_cells, tpms_type, k_s, u_A, u_B, T_inA, T_inB,
                          P_in=101325.0, dx_arr=None, dy_arr=None, *, P_inB=None):
        P_inB, cache = (P_in if P_inB is None else P_inB), {}
        for gc in grid_cells:
            key = (gc['L'], gc['t'])
            if key not in cache:
                cache[key] = (tpms_calc.compute(tpms_type, *key, u_A, T_inA, P_in, k_s),
                              tpms_calc.compute(tpms_type, *key, u_B, T_inB, P_inB, k_s))
        arrays = ZoneConfig.build_grid_geometry(Nx, Ny, grid_cells, tpms_type, k_s, dx_arr, dy_arr)
        return _attach_fluid_arrays(arrays, [(s, [cache[(c['L'], c['t'])][i] for c in grid_cells]) for i, s in enumerate('AB')])
    @staticmethod
    def build_grid_geometry(Nx, Ny, grid_cells, tpms_type, k_s, dx_arr=None, dy_arr=None):
        y_bounds = {v for gc in grid_cells for v in (gc['y0'], gc['y1'])}
        x_bounds = {v for gc in grid_cells for v in (gc['x0'], gc['x1'])}
        zone_id = _native_zones.assign(1, Nx, Ny, [(gc['x0'], gc['x1'], gc['y0'], gc['y1']) for gc in grid_cells], dx=dx_arr, dy=dy_arr)
        return {**_geometry_fields(zone_id, [(c['L'], c['t']) for c in grid_cells], tpms_type, k_s),
                'axis': 'grid', 'y_bounds': sorted(y_bounds - {0.0, 1.0}),
                'x_bounds': sorted(x_bounds - {0.0, 1.0}), 'grid_cells': grid_cells}
    @staticmethod
    def single_zone(L_mm: float, t_mm: float, tpms_type: str, k_s: float) -> 'ZoneConfig':
        return ZoneConfig(zones=[Zone('uniform', 0.0, 1.0, L_mm, t_mm)], tpms_type=tpms_type, k_s=k_s)

def compute_zone_statistics(Ta, Tb, Ts, zone_id, zones, u=None, v=None, P=None, cell_area=None):
    from tm1.physical_models._native_gateway import _native_result_balance as native
    Ta_flat, Tb_flat, Ts_flat, zid_flat = (np.ravel(reject_boolean(a)) for a in (Ta, Tb, Ts, zone_id))
    w_flat = np.ravel(reject_boolean(cell_area)) if cell_area is not None else None
    stats = []
    for zi, z in enumerate(zones):
        mask = zid_flat == zi
        if not (n := np.flatnonzero(mask).size):
            stats.append({'name': z.name, 'n_cells': 0}); continue
        w = w_flat[mask] if w_flat is not None else None
        s = dict(name=z.name, n_cells=int(n), L_mm=z.L_mm, t_mm=z.t_mm,
                 Ts_mean=float(native.zone_mean(Ts_flat[mask], w)), Ts_std=float(native.zone_std(Ts_flat[mask], w)))
        for prefix, arr in (('Ta', Ta_flat[mask]), ('Tb', Tb_flat[mask])):
            s.update({f'{prefix}_mean': float(native.zone_mean(arr, w)), f'{prefix}_std': float(native.zone_std(arr, w)),
                      f'{prefix}_min': float(native.zone_minimum(arr)), f'{prefix}_max': float(native.zone_maximum(arr))})
        if u is not None and v is not None:
            um, vm = np.ravel(reject_boolean(u))[mask], np.ravel(reject_boolean(v))[mask]
            umag = native.zone_speed_from_squared(native.zone_power_two(um), native.zone_power_two(vm))
            s.update(u_mean=float(native.zone_mean(um, w)), v_mean=float(native.zone_mean(vm, w)),
                     umag_mean=float(native.zone_mean(umag, w)),
                     umag_cv=native.zone_cv(float(native.zone_std(umag, w)), float(native.zone_mean(umag, w))))
        if P is not None:
            Pm = np.ravel(reject_boolean(P))[mask]
            s.update(P_mean=float(native.zone_mean(Pm, w)), P_min=float(native.zone_minimum(Pm)),
                     P_max=float(native.zone_maximum(Pm)), P_spread=float(native.zone_spread(Pm)))
        stats.append(s)
    return stats
