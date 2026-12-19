"""Pack full 2D and 3D preparation inputs and detach their owned native outputs."""
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import numpy as np

from . import preparation_host as host
from ._native_preparation_3d import (
    pack_input as pack_volume_input,
    run_preparation as run_volume_preparation,
)
from ._native_values import count, geometry_topology, real_array, real_scalar

__all__ = ['pack_input', 'run_preparation', 'pack_volume_input', 'run_volume_preparation']


def _real(value, name):
    """Normalize one real input. Native validation rejects nonfinite physical inputs."""
    return real_scalar(value, name=name, allow_nonfinite=True)


@dataclass
class _UniformInput:
    family: str
    topology: int
    base: tuple
    explicit_targets: tuple | None


@dataclass
class _ContinuousInput:
    family: str
    topology: int
    base: tuple
    explicit_targets: tuple | None
    controls: tuple


@dataclass
class _ZonedInput:
    family: str
    topology: int
    base: tuple
    explicit_targets: tuple | None
    kind: int
    axis: int
    regions: tuple
    model: tuple


@dataclass
class _SigmoidInput:
    family: str
    topology: int
    base: tuple
    explicit_targets: tuple | None
    kind: int
    axis: int
    regions: tuple
    model: tuple
    controls: tuple
    lut: tuple | None


def pack_input(config, targets, inlet_speed, spatial_rows):
    geometry = config.geometry
    length = _real(geometry.L_dom_m, 'geometry.L_dom_m')
    height = _real(geometry.H_dom_m, 'geometry.H_dom_m')
    nx = count(config.solver.Nx, name='solver.Nx')
    ny = count(config.solver.Ny, name='solver.Ny')
    refine = bool(config.flags.port_wall_refine)
    topology = geometry_topology(geometry.tpms)
    cell_length = _real(geometry.L_cell_mm, 'geometry.L_cell_mm')
    wall_thickness = _real(geometry.t_wall_mm, 'geometry.t_wall_mm')
    solid_k = _real(geometry.k_s_W_mK, 'geometry.k_s_W_mK')
    delta = _real(geometry.delta_levelset, 'geometry.delta_levelset')
    sides = []
    for side in 'AB':
        fluid, port = getattr(config, 'fluid_' + side), getattr(config, 'bc_' + side)
        speed = inlet_speed(fluid)
        prefix = 'fluid_' + side + '.'
        mass = fluid.mass_flow_kg_s
        fluid_index = host.FLUIDS.index(fluid.type)
        velocity = _real(speed, prefix + 'u_mps')
        temperature = _real(fluid.T_in_K, prefix + 'T_in_K')
        pressure = _real(fluid.P_in_Pa, prefix + 'P_in_Pa')
        port_dir = count(port.dir, name=f'bc_{side}.dir')
        windows = tuple(_real(getattr(port, name), f'bc_{side}.{name}')
                        for name in ('in_ctr', 'in_w', 'out_ctr', 'out_w'))
        port_tuple = (port_dir, *windows, bool(port.uniform_inlet_2d))
        sides.append((
            fluid_index,
            velocity,
            temperature,
            pressure,
            port_tuple,
            None if mass is None else _real(mass, prefix + 'mass_flow_kg_s'),
        ))
    depth = None if geometry.Lz_m is None else _real(geometry.Lz_m, 'geometry.Lz_m')
    geometry_mode = int(config.zones.enabled)
    df_mode = int(config.df_mode == 'experimental')
    nu = host.pack_nu(config.sco2_nu)
    base = (
        length,
        height,
        nx,
        ny,
        refine,
        topology,
        cell_length,
        wall_thickness,
        solid_k,
        delta,
        tuple(sides),
        depth,
        geometry_mode,
        df_mode,
        nu,
    )
    explicit = None
    if targets is not None:
        explicit = tuple([_real(targets[index], f'mass_flow_{side}_kg_s') for index, side in enumerate('AB')])
    zone_error = None
    if config.zones.enabled and config.zones.axis == 'continuous':
        spec = config.zones.config
        decision = real_array(spec['x_decision'], name='x_decision', allow_nonfinite=True)
        controls = (
            count(spec['n_ctrl_x'], name='n_ctrl_x'),
            count(spec['n_ctrl_y'], name='n_ctrl_y'),
            count(spec['spline_order'], name='spline_order'),
            bool(spec['symmetric_y']),
            tuple([_real(item, 'L_bounds') for item in spec['L_bounds']]),
            tuple([_real(item, 't_bounds') for item in spec['t_bounds']]),
            decision,
        )
        source = _ContinuousInput('continuous', topology, base, explicit, controls)
    elif config.zones.enabled:
        source, zone_error = _spatial_input(config, topology, base, explicit, spatial_rows)
    else:
        source = _UniformInput('uniform', topology, base, explicit)
    return source, zone_error


def _spatial_input(config, topology, base, explicit, spatial_rows):
    zones = config.zones
    model, rows, sigmoid, zone_error = spatial_rows(config)
    regions = tuple([
        (name, tuple(_real(item, 'zone bounds') for item in bounds),
         _real(cell, 'zone L_mm'), _real(wall, 'zone t_mm'))
        for name, bounds, cell, wall in rows
    ])
    base = (*base[:12], 2, *base[13:])
    kind = int(zones.axis == 'grid')
    axis = int(zones.axis == 'y')
    spatial_model = (_real(model['k_s'], 'k_s'), bool(config.extrap.allow), bool(sigmoid))
    if sigmoid:
        decision = real_array(zones.pareto_x_decision, name='pareto_x_decision', allow_nonfinite=True)
        controls = (
            decision,
            _real(zones.pareto_y_trans_inlet, 'pareto_y_trans_inlet'),
            _real(zones.pareto_y_trans_outlet, 'pareto_y_trans_outlet'),
        )
        source = _SigmoidInput('sigmoid', topology, base, explicit, kind, axis,
                               regions, spatial_model, controls, None)
    else:
        source = _ZonedInput('zoned', topology, base, explicit, kind, axis,
                             regions, spatial_model)
    return source, zone_error


def _copy_bytes(raw, shape=None, *, dtype=np.float64):
    result = np.frombuffer(raw, dtype=dtype).copy() if raw else np.empty(0, dtype=dtype)
    return result if shape is None else result.reshape(shape)


def _copy_grids(mapping, names, shape=None):
    return {name: _copy_bytes(mapping[name], shape) for name in names.split()}


def _copy_side(inlet, continuous):
    values = _copy_grids(inlet, 'cross_widths stream_widths row_permeability row_forchheimer '
                                'inlet_geometry outlet_geometry inlet_profile outlet_profile')
    if continuous:
        shape = inlet['cross_count'], inlet['stream_count']
        values.update(_copy_grids(inlet, 'permeability forchheimer', shape))
    return SimpleNamespace(
        **values,
        port=host.port_2d_record(inlet['port']),
        velocity_m_s=inlet['velocity_m_s'],
        seed_permeability_m2=inlet['seed_permeability_m2'],
        seed_forchheimer_per_m=inlet['seed_forchheimer_per_m'],
        properties=inlet['properties'],
        drag=host.drag_evidence(inlet['drag']),
    )


def _copy_metadata(result, accept_model):
    models, raw_evidence, notices = result.metadata()
    try:
        for index, (name, version, _side) in enumerate(models):
            accept_model(index, name, version)
    except StopIteration as problem:
        # The original model iterator exposed this cause for a failed record.
        raise RuntimeError('generator raised StopIteration') from problem
    return host.model_evidence(raw_evidence), list(notices)


def _copy_case(result):
    """Detach the fields present in this result family while its handle is live."""
    snap = result.snapshot()
    shape = snap['nx'], snap['ny']
    continuous = snap['continuous']
    spatial = snap['spatial']
    fields = _copy_grids(snap, 'dx dy x_edges y_edges x_breaks y_breaks')
    fields.update(_copy_grids(snap, 'cell_length wall_thickness total_porosity solid_conductivity hydraulic_radius', shape))
    for name in ('nx', 'ny', 'epsilon', 'epsilon_a', 'epsilon_b', 'area_density_per_m', 'hydraulic_diameter_m',
                 'uniform_solid_conductivity', 'hydraulic_radius_m', 'cell_length_m', 'wall_thickness_m', 'split_a'):
        fields[name] = snap[name]
    prepared = SimpleNamespace(
        **fields,
        co2_active=bool(snap['co2_active']),
        property_geometry=list(snap['property_geometry']),
        sides=[_copy_side(item, continuous) for item in snap['sides']],
    )
    case = SimpleNamespace(prepared=prepared, continuous=continuous, spatial=spatial,
                           side_geometry=list(snap['side_geometry']) if snap['side_geometry'] is not None else None)
    if continuous or spatial:
        case.design_pore_porosity = _copy_bytes(snap['design_pore_porosity'], shape)
        case.area_density_per_m = _copy_bytes(snap['area_density_per_m_field'], shape)
        case.hydraulic_diameter_m = _copy_bytes(snap['hydraulic_diameter_m_field'], shape)
        case.fluid_conductivity = [_copy_bytes(item, shape) for item in snap['fluid_conductivity']]
    if spatial:
        case.kind, case.axis = snap['kind'], snap['axis']
        case.thermal_porosity = _copy_bytes(snap['thermal_porosity'], shape)
        case.design_area_density_per_m = _copy_bytes(snap['design_area_density_per_m'], shape)
        case.zone_id = _copy_bytes(snap['zone_id'], shape, dtype=np.int32)
        case.volumetric_transfer = [_copy_bytes(item, shape) for item in snap['volumetric_transfer']]
        if snap['kind'] == 0:
            case.regions = [
                SimpleNamespace(
                    region=host.zone_region_record(reg),
                    property_geometry=list(prop_geom),
                    properties=list(props),
                )
                for reg, prop_geom, props in snap['regions']
            ]
            case.region_hydraulic_radii_m = _copy_bytes(snap['region_hydraulic_radii_m'], (len(snap['regions']),))
    return case


def run_preparation(name, source, *, chi, allow, validate, policy, water_error, finish, load_table=None,
                    per_cell_hx_transfer=False, allow_nonuniform_cell_length=False,
                    allow_coupled_lt_sensitivity=False):
    """Run one planar operation and deliver its flow or detached case to the host."""
    options = (2 if policy.chi_error is not None else int(chi is not None), bool(allow), 0. if chi is None else float(chi))
    if allow_coupled_lt_sensitivity:
        options = (*options, bool(per_cell_hx_transfer), bool(allow_nonuniform_cell_length), True)
    elif allow_nonuniform_cell_length:
        options = (*options, bool(per_cell_hx_transfer), True)
    elif per_cell_hx_transfer:
        options = (*options, True)
    with host.operation(name, source, options, validate, water_error, observe_range=policy.observe_range,
                        observe_notice=policy.observe_notice, observe_event=policy.observe_event,
                        chi_error=policy.chi_error, load_table=load_table) as result:
        return finish(tuple(result.capacities), tuple(result.speeds),
                      partial(_copy_case, result), partial(_copy_metadata, result))
