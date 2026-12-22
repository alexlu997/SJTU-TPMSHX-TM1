from __future__ import annotations

import math
from typing import Any

import numpy as np

from tm1.data_types.compute_config import (
    PartialBCConfig,
    bc_to_dict,
    reject_removed_grid_options,
    reject_retired_research_options,
    validate_fixed_port_grid,
)
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.data_types.validator import cross_axes_for_dir, validate_geometry
from tm1.physical_models.grid import build_fixed_port_grid, build_grid_2d, max_cells_3d
from tm1.preprocess.preflight import _PORT_MIN_CELLS, _RICHARDSON_WARN_CELLS, _STREAM_MIN_CELLS

FORMAT = 'tm1.grid-preview/0'
MAX_AXIS_EDGES_SUM = 200_000
_ALIGN_TOL_M = 1e-9

_FACE_BY_DIR = {
    0: ('x_min', 'x_max', (1, 0, 0)),
    1: ('x_max', 'x_min', (-1, 0, 0)),
    2: ('y_min', 'y_max', (0, 1, 0)),
    3: ('y_max', 'y_min', (0, -1, 0)),
    4: ('z_min', 'z_max', (0, 0, 1)),
    5: ('z_max', 'z_min', (0, 0, -1)),
}
_STREAM_AXIS = {0: 'x', 1: 'x', 2: 'y', 3: 'y', 4: 'z', 5: 'z'}
_DIR_INDEX = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2}
_EDGE_AT_MAX = {0: (False, True), 1: (True, False), 2: (False, True), 3: (True, False), 4: (False, True), 5: (True, False)}


def _pos_float(value: Any, name: str) -> float:
    reject_boolean(value)
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f'{name} must be finite and > 0')
    return float(value)


def _opt_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    reject_boolean(value)
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f'{name} must be finite')
    return float(value)


def _pos_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value


def _diag(code: str, message: str, **details: Any) -> dict[str, Any]:
    return {'code': code, 'message': message, 'details': details}


def _parse_bc(raw: Any, *, side: str, is_3d: bool, L: float, H: float, Lz: float | None) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f'bc_{side} must be a mapping')
    allowed = {'dir', 'in_ctr', 'in_w', 'out_ctr', 'out_w', 'in_z_ctr', 'in_z_w', 'out_z_ctr', 'out_z_w', 'uniform_inlet_2d'}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f'unknown bc_{side} fields: {sorted(unknown)}')
    d = raw.get('dir', 0 if side == 'A' else 3)
    if type(d) is not int or not 0 <= d < (6 if is_3d else 4):
        raise ValueError(f'bc_{side}.dir must be an integer in 0..{5 if is_3d else 3}')
    in_ctr = _opt_float(raw.get('in_ctr', 0.0), f'bc_{side}.in_ctr')
    in_w = _opt_float(raw.get('in_w', 0.0), f'bc_{side}.in_w')
    out_ctr = _opt_float(raw.get('out_ctr', 0.0), f'bc_{side}.out_ctr')
    out_w = _opt_float(raw.get('out_w', 0.0), f'bc_{side}.out_w')
    in_z_ctr = _opt_float(raw.get('in_z_ctr'), f'bc_{side}.in_z_ctr')
    in_z_w = _opt_float(raw.get('in_z_w'), f'bc_{side}.in_z_w')
    out_z_ctr = _opt_float(raw.get('out_z_ctr'), f'bc_{side}.out_z_ctr')
    out_z_w = _opt_float(raw.get('out_z_w'), f'bc_{side}.out_z_w')
    in_ctr = 0.0 if in_ctr is None else in_ctr
    in_w = 0.0 if in_w is None else in_w
    out_ctr = 0.0 if out_ctr is None else out_ctr
    out_w = 0.0 if out_w is None else out_w
    if not is_3d and any(v is not None for v in (in_z_ctr, in_z_w, out_z_ctr, out_z_w)):
        raise ValueError(f'bc_{side} z-axis port coordinates are not supported in 2D')
    if (in_w <= 0.0) != (out_w <= 0.0):
        raise ValueError(f'bc_{side}.in_w and out_w must both be positive, or both be <= 0')
    bc = PartialBCConfig(
        dir=d, in_ctr=in_ctr, in_w=in_w, out_ctr=out_ctr, out_w=out_w,
        in_z_ctr=in_z_ctr, in_z_w=in_z_w, out_z_ctr=out_z_ctr, out_z_w=out_z_w,
        uniform_inlet_2d=bool(raw.get('uniform_inlet_2d', False)),
    )
    port = bc_to_dict(bc, L, H, side='A', with_z=is_3d)
    errors: list[dict[str, Any]] = []
    cross_axes = [a.lower() for a in cross_axes_for_dir(d)]
    if is_3d:
        for end, role in (('in', 'inlet'), ('out', 'outlet')):
            zc, zw = port.get(f'{end}_z_ctr'), port.get(f'{end}_z_w')
            if (zc is None) != (zw is None):
                errors.append(_diag(
                    'grid.port_pair_incomplete',
                    f'Fluid {side} {role} {cross_axes[1]} centre and width must be set together.',
                    side=side, role=role, axis=cross_axes[1],
                ))
            elif zw is not None and zw <= 0.0:
                raise ValueError(f'bc_{side}.{end}_z_w must be > 0 when set')
    return port, errors


def _coverage_1d(edges: np.ndarray, lo: float, hi: float) -> dict[str, Any]:
    indices = []
    for i in range(len(edges) - 1):
        e0, e1 = float(edges[i]), float(edges[i + 1])
        if max(0.0, min(e1, hi) - max(e0, lo)) / (e1 - e0) > 0.01:
            indices.append(i)
    lo_aligned = bool(np.any(np.abs(edges - lo) <= _ALIGN_TOL_M))
    hi_aligned = bool(np.any(np.abs(edges - hi) <= _ALIGN_TOL_M))
    return {
        'cell_count': len(indices),
        'first_index': indices[0] if indices else None,
        'last_index': indices[-1] if indices else None,
        'aligned_edges': lo_aligned and hi_aligned,
    }


def preview_grid_config(config: dict[str, Any]) -> dict[str, Any]:
    """Compute a pure-geometry grid and port preview without invoking fluid properties or prepare_case."""
    if not isinstance(config, dict):
        raise ValueError('config must be a mapping')
    reject_retired_research_options(config)
    raw_flags = config.get('flags')
    if raw_flags is not None and not isinstance(raw_flags, dict):
        raise ValueError('flags must be a mapping')
    flags = dict(raw_flags) if raw_flags is not None else {}
    reject_retired_research_options(flags)
    reject_removed_grid_options(flags, prefix='flags.')

    geom = config.get('geometry')
    solver = config.get('solver')
    if not isinstance(geom, dict):
        raise ValueError('geometry must be a mapping')
    if not isinstance(solver, dict):
        raise ValueError('solver must be a mapping')

    L = _pos_float(geom.get('L_dom_m'), 'geometry.L_dom_m')
    H = _pos_float(geom.get('H_dom_m'), 'geometry.H_dom_m')
    raw_lz = geom.get('Lz_m')
    Lz = _pos_float(raw_lz, 'geometry.Lz_m') if raw_lz is not None else None

    Nx = _pos_int(solver.get('Nx'), 'solver.Nx')
    Ny = _pos_int(solver.get('Ny'), 'solver.Ny')
    Nz = _pos_int(solver.get('Nz', 1), 'solver.Nz')
    is_3d = Nz >= 2
    dimension = 3 if is_3d else 2
    if is_3d and Lz is None:
        raise ValueError(f'geometry.Lz_m is required when solver.Nz={Nz} >= 2')

    if (Nx + Ny + (Nz if is_3d else 0)) > MAX_AXIS_EDGES_SUM:
        raise ValueError(f'requested axis counts exceed preview edge limit ({MAX_AXIS_EDGES_SUM})')
    if is_3d:
        cap = max_cells_3d()
        if Nx * Ny * Nz > cap:
            raise ValueError(f'requested 3D cell count {Nx * Ny * Nz:,} exceeds limit {cap:,}')

    fixed_x = flags.get('fixed_port_x_cells')
    if isinstance(fixed_x, list):
        fixed_x = tuple(fixed_x)
    if fixed_x is not None:
        validate_fixed_port_grid(fixed_x, nx=Nx, is_3d=is_3d)

    requested_shape = [Nx, Ny, Nz] if is_3d else [Nx, Ny]
    domain_m = [L, H, Lz] if is_3d else [L, H]
    spans = {'x': L, 'y': H, **({'z': Lz} if is_3d else {})}

    warnings_list: list[dict[str, Any]] = []
    errors_list: list[dict[str, Any]] = []

    if all(k in geom for k in ('L_cell_mm', 't_wall_mm')):
        l_cell = _pos_float(geom['L_cell_mm'], 'geometry.L_cell_mm')
        t_wall = _pos_float(geom['t_wall_mm'], 'geometry.t_wall_mm')
        k_s = _pos_float(geom.get('k_s_W_mK', 16.0), 'geometry.k_s_W_mK')
        if t_wall >= l_cell:
            errors_list.append(_diag(
                'geometry.invalid', 'Use a wall thinner than the cell length.',
                field='t_wall_mm', detail='t_wall_mm must be smaller than L_cell_mm',
            ))
        else:
            try:
                for item in validate_geometry(L, H, Lz, l_cell, t_wall, ks=k_s, is_3d=is_3d):
                    detail = {'detail': item.message}
                    if getattr(item, 'field', None):
                        detail['field'] = item.field
                    if item.severity == 'error':
                        errors_list.append(_diag('geometry.invalid', item.message, **detail))
                    else:
                        warnings_list.append(_diag('geometry.warning', item.message, **detail))
            except ValueError as exc:
                errors_list.append(_diag('geometry.invalid', str(exc), detail=str(exc)))

    port_a, err_a = _parse_bc(config.get('bc_A'), side='A', is_3d=is_3d, L=L, H=H, Lz=Lz)
    port_b, err_b = _parse_bc(config.get('bc_B'), side='B', is_3d=is_3d, L=L, H=H, Lz=Lz)
    errors_list.extend(err_a)
    errors_list.extend(err_b)
    side_ports = [('A', port_a), ('B', port_b)]

    # Validate physical port bounds before building the grid.
    for side, port in side_ports:
        cross_axes = [a.lower() for a in cross_axes_for_dir(port['dir'])]
        for cross_idx, axis in enumerate(cross_axes[:dimension - 1]):
            span = spans[axis]
            for end, role in (('in', 'inlet'), ('out', 'outlet')):
                prefix = f'{end}_z_' if cross_idx else f'{end}_'
                ctr = port.get(prefix + 'ctr')
                width = port.get(prefix + 'w')
                if ctr is None and width is None:
                    continue
                if ctr is None or width is None:
                    continue
                lo, hi = ctr - width / 2.0, ctr + width / 2.0
                if lo < -_ALIGN_TOL_M or hi > span + _ALIGN_TOL_M:
                    errors_list.append(_diag(
                        'grid.port_out_of_domain',
                        f'Fluid {side} {role} [{lo * 1e3:.2f}, {hi * 1e3:.2f}] mm exceeds {axis} domain [0, {span * 1e3:.2f}] mm.',
                        side=side, role=role, axis=axis, lo_m=lo, hi_m=hi, span_m=span,
                    ))

    axes_payload = None
    grid_edges: dict[str, np.ndarray] = {}
    grid_kind: str | None = None
    breaks_map: dict[str, list[float]] = {'x': [], 'y': [], 'z': []}

    if not errors_list:
        try:
            ports_arg = [port_a, port_b]
            if fixed_x is not None:
                widths = build_fixed_port_grid((L, H, Lz), (Nx, Ny, Nz), ports_arg, fixed_x)
                grid_kind = 'fixed-x-uniform-yz'
            elif not is_3d:
                dx, dy, x_breaks, y_breaks = build_grid_2d(L, H, Nx, Ny, ports_arg)
                widths = (dx, dy)
                breaks_map['x'] = [float(v) for v in x_breaks]
                breaks_map['y'] = [float(v) for v in y_breaks]
                grid_kind = 'port-aligned' if (x_breaks or y_breaks) else 'uniform'
            else:
                widths = tuple(np.full(n, span / n, dtype=float) for span, n in zip((L, H, Lz), (Nx, Ny, Nz)))
                grid_kind = 'uniform'

            axes_payload = {}
            for axis, w in zip(('x', 'y', 'z')[:dimension], widths):
                arr = np.asarray(w, dtype=np.float64)
                edges = np.r_[0.0, np.cumsum(arr)]
                edges[-1] = spans[axis]
                grid_edges[axis] = edges
                axes_payload[axis] = {
                    'count': int(arr.size),
                    'edges': [float(v) for v in edges],
                    'min_width': float(arr.min()),
                    'max_width': float(arr.max()),
                    'breaks': breaks_map[axis],
                }
        except ValueError as exc:
            errors_list.append(_diag('grid.build_failed', str(exc), reason=str(exc)))

    ports_payload: list[dict[str, Any]] = []
    if axes_payload is not None and not errors_list:
        actual_counts = {axis: axes_payload[axis]['count'] for axis in axes_payload}
        for side, port in side_ports:
            d = port['dir']
            stream = _STREAM_AXIS[d]
            n_stream = actual_counts[stream]
            if n_stream < _STREAM_MIN_CELLS:
                warnings_list.append(_diag(
                    'grid.stream_under_resolved',
                    f'Fluid {side}: stream axis {stream} has only {n_stream} cells (< {_STREAM_MIN_CELLS}).',
                    side=side, axis=stream, cells=n_stream, minimum=_STREAM_MIN_CELLS,
                ))
            in_face, out_face, flow_vec = _FACE_BY_DIR[d]
            in_max, out_max = _EDGE_AT_MAX[d]
            cross_axes = [a.lower() for a in cross_axes_for_dir(d)][:dimension - 1]
            for end, role, face, at_max in (('in', 'inlet', in_face, in_max), ('out', 'outlet', out_face, out_max)):
                ranges_m: dict[str, list[float]] = {}
                cov_axes: dict[str, dict[str, Any]] = {}
                center = [0.0] * dimension
                stream_idx = _DIR_INDEX[d]
                center[stream_idx] = spans[stream] if at_max else 0.0
                full_face = True
                for cross_idx, axis in enumerate(cross_axes):
                    span = spans[axis]
                    prefix = f'{end}_z_' if cross_idx else f'{end}_'
                    ctr = port.get(prefix + 'ctr')
                    width = port.get(prefix + 'w')
                    if ctr is None and width is None:
                        ctr, width = span / 2.0, span
                    lo, hi = float(ctr - width / 2.0), float(ctr + width / 2.0)
                    ranges_m[axis] = [lo, hi]
                    center['xyz'.index(axis)] = float(ctr)
                    if abs(lo) > _ALIGN_TOL_M or abs(hi - span) > _ALIGN_TOL_M:
                        full_face = False
                    cov = _coverage_1d(grid_edges[axis], lo, hi)
                    cov_axes[axis] = cov
                    if cov['cell_count'] == 0:
                        errors_list.append(_diag(
                            'grid.port_zero_coverage',
                            f'Fluid {side} {role} covers 0 cells on {axis} axis (width {width * 1e3:.2f} mm).',
                            side=side, role=role, axis=axis, width_m=float(width),
                        ))
                    elif cov['cell_count'] < _PORT_MIN_CELLS:
                        warnings_list.append(_diag(
                            'grid.port_under_resolved',
                            f'Fluid {side} {role} covers only {cov["cell_count"]} cell(s) on {axis} axis (< {_PORT_MIN_CELLS}).',
                            side=side, role=role, axis=axis, cells=cov['cell_count'],
                            minimum=_PORT_MIN_CELLS, width_m=float(width),
                        ))
                ports_payload.append({
                    'side': side,
                    'role': role,
                    'dir': d,
                    'face': face,
                    'flow_direction': list(flow_vec[:dimension]),
                    'full_face': full_face,
                    'physical_opening': {
                        'center_m': center,
                        'ranges_m': ranges_m,
                    },
                    'discrete_coverage': {
                        'axes': cov_axes,
                    },
                })

        if not is_3d:
            fine_nx, fine_ny = actual_counts['x'] * 2, actual_counts['y'] * 2
            fine_cells = fine_nx * fine_ny
            if fine_cells > _RICHARDSON_WARN_CELLS:
                warnings_list.append(_diag(
                    'grid.richardson_large',
                    f'Richardson 2× grid would be {fine_nx} × {fine_ny} = {fine_cells:,} cells.',
                    fine_nx=fine_nx, fine_ny=fine_ny, fine_cells=fine_cells, limit=_RICHARDSON_WARN_CELLS,
                ))

    if errors_list:
        return {
            'format': FORMAT,
            'dimension': dimension,
            'requested_shape': requested_shape,
            'actual_shape': None,
            'cell_count': 0,
            'grid_kind': None,
            'length_unit': 'm',
            'domain_m': domain_m,
            'axes': None,
            'ports': [],
            'warnings': warnings_list,
            'errors': errors_list,
        }

    actual_shape = [axes_payload[a]['count'] for a in ('x', 'y', 'z')[:dimension]]
    cell_count = math.prod(actual_shape)
    return {
        'format': FORMAT,
        'dimension': dimension,
        'requested_shape': requested_shape,
        'actual_shape': actual_shape,
        'cell_count': cell_count,
        'grid_kind': grid_kind,
        'length_unit': 'm',
        'domain_m': domain_m,
        'axes': axes_payload,
        'ports': ports_payload,
        'warnings': warnings_list,
        'errors': [],
    }
