import math
import os

from tm1.physical_models._native_gateway import _native_grid
from tm1.data_types.numeric_inputs import reject_boolean

SHANGHAI_GRID_2D = (84, 24, 1)
SHANGHAI_GRID_3D = (92, 14, 10)

def suggest_grid_3d(L_dom: float, H_dom: float, Lz_dom: float,
                    D_h: float, max_cells: int = 50_000) -> tuple[int, int, int]:
    lengths = reject_boolean((L_dom, H_dom, Lz_dom))
    reject_boolean((D_h, max_cells))
    for name, value in zip(('L_dom', 'H_dom', 'Lz_dom', 'D_h'), (*lengths, D_h)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and > 0, got {value}')
    minimum = (14, 8, 3)
    if max_cells < math.prod(minimum):
        raise ValueError(f'Grid budget {max_cells} is below the required minimum '
                         f'{minimum} ({math.prod(minimum)} cells)')
    return _native_grid.suggest(lengths, D_h, max_cells, minimum)

def max_cells_3d():
    return int(os.environ.get('TPMSHX_MAX_CELLS_3D', '2000000'))

def build_fixed_port_grid(lengths, counts, ports, x_cells):
    return _native_grid.fixed_port_grid(lengths, counts, ports, x_cells, max_cells_3d())

def _aligned_grid(N, L, breakpoints):
    return _native_grid.aligned(N, _native_grid.aligned_bounds(L, breakpoints))

def build_grid_2d(L, H, Nx, Ny, ports):
    ports = tuple(ports)
    rows = []
    for port in ports:
        row = dict(port)
        for end in ('in', 'out'):
            row[f'{end}_ctr'] = port.get(f'{end}_ctr', port['in_ctr'])
            row[f'{end}_w'] = port.get(f'{end}_w', port['in_w'])
        rows.append(row)
    x_breaks = set(_native_grid.breaks_2d((L, H), rows, 0))
    y_breaks = set(_native_grid.breaks_2d((L, H), rows, 1))
    dx = _aligned_grid(Nx, L, list(x_breaks))
    dy = _aligned_grid(Ny, H, list(y_breaks))
    return dx, dy, tuple(sorted(x_breaks)), tuple(sorted(y_breaks))

def _port_overlap_1d(widths, lo, hi, *, staggered=False):
    return _native_grid.overlap(widths, lo, hi, staggered=staggered)

def _port_fractions_1d(widths, lo, hi, *, uniform=False):
    return _native_grid.fractions(widths, lo, hi, uniform=uniform)
