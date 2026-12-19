"""Pack 3D preparation inputs and detach owned native outputs."""
from dataclasses import dataclass
import sys
from types import SimpleNamespace

import numpy as np

from tm1.data_types.numeric_inputs import reject_boolean
from . import preparation_host as host
from ._native_values import TOPOLOGY_CODES, count, grid_count, real_array, real_scalar


_SIZE_T_MAX = sys.maxsize * 2 + 1


@dataclass
class _ContinuousInput3D:
    family: str
    base: tuple
    explicit_targets: tuple | None
    controls: tuple


@dataclass
class _SpatialInput3D:
    family: str
    base: tuple
    explicit_targets: tuple | None
    cells: tuple


def _real(value, name):
    # Native validation rejects nonfinite physical inputs with ValueError.
    return real_scalar(value, name=name, allow_nonfinite=True)


def _detach_array(raw, shape=None):
    """Wrap one immutable native float64 bytes buffer as a read-only ndarray."""
    values = np.frombuffer(raw, dtype=np.float64) if raw else np.frombuffer(b'', dtype=np.float64)
    return values if shape is None else values.reshape(shape)


def _pack_port_3d(port, side):
    direction = count(port.dir, name=f'bc_{side}.dir')
    full_width = port.in_w <= 0. and port.out_w <= 0.
    ends = []
    for end in ('in', 'out'):
        row = []
        for column, name in enumerate(('ctr', 'w', 'z_ctr', 'z_w')):
            key = end + '_' + name
            value = getattr(port, key)
            if full_width and column < 2:
                value = 0.
            row.append(None if value is None else _real(value, key))
        ends.append(tuple(row))
    return (direction, True, tuple(ends))


def pack_input(config, targets, inlet_speed, max_cells):
    """Pack one 3D preparation input record."""
    geometry = config.geometry
    errors = {}
    lengths = (
        _real(geometry.L_dom_m, 'geometry.L_dom_m'),
        _real(geometry.H_dom_m, 'geometry.H_dom_m'),
        _real(geometry.Lz_m, 'geometry.Lz_m'),
    )
    counts = []
    for axis, value in enumerate((config.solver.Nx, config.solver.Ny, config.solver.Nz)):
        try:
            counts.append(grid_count(value))
        except (TypeError, ValueError, OverflowError) as problem:
            errors['count' + str(axis)] = problem
            counts.append(2)
    bounded_max = min(max(max_cells, 0), _SIZE_T_MAX)
    refine = bool(config.flags.port_wall_refine)
    topology = TOPOLOGY_CODES.get(geometry.tpms, 0)
    cell_length = _real(geometry.L_cell_mm, 'geometry.L_cell_mm')
    wall_thickness = _real(geometry.t_wall_mm, 'geometry.t_wall_mm')
    solid_k = _real(geometry.k_s_W_mK, 'geometry.k_s_W_mK')
    delta = _real(geometry.delta_levelset, 'geometry.delta_levelset')
    continuous = config.zones.enabled and config.zones.axis == 'continuous'
    geometry_mode = 1 if continuous else 2 if config.zones.enabled and config.zones.axis == 'grid' else 0
    df_mode = int(config.df_mode == 'experimental')
    sides = []
    for side in 'AB':
        fluid, port = getattr(config, 'fluid_' + side), getattr(config, 'bc_' + side)
        raw_port = _pack_port_3d(port, side)
        speed = inlet_speed(fluid)
        prefix, mass = 'fluid_' + side + '.', fluid.mass_flow_kg_s
        sides.append((
            host.FLUIDS.index(fluid.type) if fluid.type in host.FLUIDS else 0,
            _real(speed, prefix + 'u_mps'),
            _real(fluid.T_in_K, prefix + 'T_in_K'),
            _real(fluid.P_in_Pa, prefix + 'P_in_Pa'),
            raw_port,
            None if mass is None else _real(mass, prefix + 'mass_flow_kg_s'),
        ))
    base = (
        lengths,
        tuple(counts),
        bounded_max,
        refine,
        topology,
        cell_length,
        wall_thickness,
        solid_k,
        delta,
        tuple(sides),
        geometry_mode,
        df_mode,
        host.pack_nu(config.sco2_nu),
    )
    if config.flags.fixed_port_x_cells is not None:
        base += (tuple(grid_count(n) for n in config.flags.fixed_port_x_cells),)
    explicit = None
    if targets is not None:
        explicit = tuple([_real(targets[index], f'mass_flow_{side}_kg_s') for index, side in enumerate('AB')])
    if continuous:
        spec = config.zones.config
        decision = real_array(spec['x_decision'], name='x_decision', allow_nonfinite=True)
        controls = (
            count(spec['n_ctrl_x'], name='n_ctrl_x'),
            count(spec['n_ctrl_y'], name='n_ctrl_y'),
            count(spec['n_ctrl_z'], name='n_ctrl_z') if 'n_ctrl_z' in spec else None,
            count(spec['spline_order'], name='spline_order'),
            bool(spec['symmetric_y']),
            tuple([_real(item, 'L_bounds') for item in spec['L_bounds']]),
            tuple([_real(item, 't_bounds') for item in spec['t_bounds']]),
            decision,
        )
        source = _ContinuousInput3D('continuous', base, explicit, controls)
    else:
        rows = config.zones.grid['cells'] if config.zones.enabled and config.zones.axis == 'grid' else []
        bounds_list = [tuple([_real(row[key], 'grid cell ' + key) for key in ('x0', 'x1', 'y0', 'y1')])
                       for row in rows]
        cell_l = [0.] * len(rows)
        cell_t = [0.] * len(rows)
        for key, target in (('L', cell_l), ('t', cell_t)):
            for index, row in enumerate(rows):
                try:
                    target[index] = float(reject_boolean(row[key]))
                except (KeyError, TypeError, ValueError, OverflowError) as problem:
                    errors.setdefault('cells', problem)
        cells = tuple((bounds_list[i], cell_l[i], cell_t[i]) for i in range(len(rows)))
        source = _SpatialInput3D('spatial', base, explicit, cells)
    return source, errors


def _copy_side(current, shape):
    port = host.port_3d_record(current['port'])
    axes = tuple(current['axes'])
    cross_shape = shape[axes[0]], shape[axes[2]]
    inlet_opening = _detach_array(current['inlet_opening'], cross_shape)
    outlet_opening = _detach_array(current['outlet_opening'], cross_shape)
    drag = host.drag_evidence(current['drag']) if current['drag'] is not None else None
    raw_sf = current.get('forchheimer_scale_field')
    forchheimer_scale_field = _detach_array(raw_sf, shape) if raw_sf is not None else None
    return SimpleNamespace(
        port=port,
        axes=axes,
        inlet_opening=inlet_opening,
        outlet_opening=outlet_opening,
        rho=current['rho'],
        mu=current['mu'],
        cp=current['cp'],
        k_f=current['k_f'],
        drag=drag,
        forchheimer_scale_field=forchheimer_scale_field,
    )


def _copy_case(result):
    """Detach every native 3D preparation field while its handle is live."""
    snap = result.snapshot()
    widths = tuple([_detach_array(item) for item in snap['widths']])
    shape = tuple([len(item) for item in widths])
    edges = tuple([_detach_array(item) for item in snap['edges']])
    fields = {
        name: _detach_array(snap[name], shape)
        for name in (
            'cell_length', 'wall_thickness', 'total_porosity', 'side_porosity',
            'permeability', 'forchheimer', 'solid_conductivity',
        )
    }
    continuous = snap['continuous']
    side_b_porosity = None if continuous else _detach_array(snap['side_b_porosity'], shape)
    thermal_fields = None
    if snap['thermal_fields'] is not None:
        area_raw, dh_raw, por_raw = snap['thermal_fields']
        thermal_fields = SimpleNamespace(
            area_density_per_m=_detach_array(area_raw, shape),
            hydraulic_diameter_m=_detach_array(dh_raw, shape),
            thermal_porosity=_detach_array(por_raw, shape),
        )
    side_geometry = (tuple([tuple(row) for row in snap['side_geometry']])
                     if snap['side_geometry'] is not None else None)
    sides = tuple([_copy_side(item, shape) for item in snap['sides']])
    models = [(name, version) for name, version, _side in snap['models']]
    model_evidence = host.model_evidence(snap['model_evidence'])
    notices = list(snap['notices'])
    return SimpleNamespace(
        continuous=continuous,
        widths=widths,
        edges=edges,
        shape=shape,
        **fields,
        side_b_porosity=side_b_porosity,
        geometry=snap['geometry'],
        co2_active=bool(snap['co2_active']),
        uniform_solid_conductivity=snap['uniform_solid_conductivity'],
        split_a=snap['split_a'],
        thermal_fields=thermal_fields,
        side_geometry=side_geometry,
        sides=sides,
        models=models,
        model_evidence=model_evidence,
        notices=notices,
    )


def run_preparation(action, source, *, chi, allow, validate, policy, water_error,
                    per_cell_hx_transfer=False, allow_nonuniform_cell_length=False,
                    allow_coupled_lt_sensitivity=False):
    """Run one 3D preparation operation and return detached Python values."""
    options = (2 if policy.chi_error is not None else int(chi is not None), bool(allow), 0. if chi is None else float(chi))
    if allow_coupled_lt_sensitivity:
        options = (*options, bool(per_cell_hx_transfer), bool(allow_nonuniform_cell_length), True)
    elif allow_nonuniform_cell_length:
        options = (*options, bool(per_cell_hx_transfer), True)
    elif per_cell_hx_transfer:
        options = (*options, True)
    with host.volume_operation(action, source, options, validate, policy, water_error) as result:
        if action == 'prepare_inlet_mass_capacities':
            return tuple(result.capacities)
        speeds = tuple(result.speeds)
        if action == 'resolve_inlet_flow':
            return speeds
        return speeds, _copy_case(result)
