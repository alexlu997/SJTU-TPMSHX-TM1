from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
import numpy as np
from . import preparation_host as host
from ._native_preparation_3d import pack_input as pack_volume_input, run_preparation as run_volume_preparation
from ._native_values import count, geometry_topology, real_array, real_scalar

__all__ = ['pack_input', 'run_preparation', 'pack_volume_input', 'run_volume_preparation']


def _real(value, name):
    return real_scalar(value, name=name, allow_nonfinite=True)


@dataclass
class _UniformInput:
    family: str
    topology: int
    base: dict
    explicit_targets: tuple | None


@dataclass
class _ContinuousInput(_UniformInput):
    controls: dict


@dataclass
class _ZonedInput(_UniformInput):
    kind: int
    axis: int
    regions: tuple
    model: dict


@dataclass
class _SigmoidInput(_ZonedInput):
    controls: dict
    lut: dict | None


def pack_input(config, targets, inlet_speed, spatial_rows):
    geom = config.geometry
    topology, sides = geometry_topology(geom.tpms), []
    for side in 'AB':
        fluid, port = getattr(config, 'fluid_' + side), getattr(config, 'bc_' + side)
        p = f'fluid_{side}.'
        sides.append({
            'fluid': host.FLUIDS.index(fluid.type),
            'u_mps': _real(inlet_speed(fluid), p + 'u_mps'),
            'T_in_K': _real(fluid.T_in_K, p + 'T_in_K'),
            'P_in_Pa': _real(fluid.P_in_Pa, p + 'P_in_Pa'),
            'port': {
                'direction': count(port.dir, name=f'bc_{side}.dir'),
                'in_ctr': _real(port.in_ctr, f'bc_{side}.in_ctr'),
                'in_w': _real(port.in_w, f'bc_{side}.in_w'),
                'out_ctr': _real(port.out_ctr, f'bc_{side}.out_ctr'),
                'out_w': _real(port.out_w, f'bc_{side}.out_w'),
                'uniform_inlet_2d': bool(port.uniform_inlet_2d),
            },
            'mass_flow_kg_s': None if fluid.mass_flow_kg_s is None else _real(fluid.mass_flow_kg_s, p + 'mass_flow_kg_s'),
        })
    base = {
        'L_dom_m': _real(geom.L_dom_m, 'geometry.L_dom_m'),
        'H_dom_m': _real(geom.H_dom_m, 'geometry.H_dom_m'),
        'Nx': count(config.solver.Nx, name='solver.Nx'),
        'Ny': count(config.solver.Ny, name='solver.Ny'),
        'port_wall_refine': bool(config.flags.port_wall_refine),
        'topology': topology,
        'L_cell_mm': _real(geom.L_cell_mm, 'geometry.L_cell_mm'),
        't_wall_mm': _real(geom.t_wall_mm, 'geometry.t_wall_mm'),
        'k_s_W_mK': _real(geom.k_s_W_mK, 'geometry.k_s_W_mK'),
        'delta_levelset': _real(geom.delta_levelset, 'geometry.delta_levelset'),
        'sides': tuple(sides),
        'physical_depth_m': None if geom.Lz_m is None else _real(geom.Lz_m, 'geometry.Lz_m'),
        'geometry_mode': int(config.zones.enabled),
        'df_mode': int(config.df_mode == 'experimental'),
        'sco2_nu': host.pack_nu(config.sco2_nu),
    }
    explicit = None if targets is None else tuple(_real(targets[i], f'mass_flow_{s}_kg_s') for i, s in enumerate('AB'))
    if config.zones.enabled and config.zones.axis == 'continuous':
        spec = config.zones.config
        controls = {
            'nx': count(spec['n_ctrl_x'], name='n_ctrl_x'),
            'ny': count(spec['n_ctrl_y'], name='n_ctrl_y'),
            'order': count(spec['spline_order'], name='spline_order'),
            'symmetric_y': bool(spec['symmetric_y']),
            'cell_bounds_mm': tuple(_real(v, 'L_bounds') for v in spec['L_bounds']),
            'wall_bounds_mm': tuple(_real(v, 't_bounds') for v in spec['t_bounds']),
            'decision_mm': real_array(spec['x_decision'], name='x_decision', allow_nonfinite=True),
        }
        return _ContinuousInput('continuous', topology, base, explicit, controls), None
    if config.zones.enabled:
        return _spatial_input(config, topology, base, explicit, spatial_rows)
    return _UniformInput('uniform', topology, base, explicit), None


def _spatial_input(config, topology, base, explicit, spatial_rows):
    zones = config.zones
    model, rows, sigmoid, zone_error = spatial_rows(config)
    regions = tuple(
        {
            'name': name,
            'bounds': tuple(_real(v, 'zone bounds') for v in bounds),
            'cell_length_mm': _real(cell, 'zone L_mm'),
            'wall_thickness_mm': _real(wall, 'zone t_mm'),
        }
        for name, bounds, cell, wall in rows
    )
    base = {**base, 'geometry_mode': 2}
    kind, axis = int(zones.axis == 'grid'), int(zones.axis == 'y')
    spatial_model = {
        'k_s': _real(model['k_s'], 'k_s'),
        'allow_extrapolation': bool(config.extrap.allow),
        'load_default_lut': bool(sigmoid),
    }
    if sigmoid:
        controls = {
            'decision_mm': real_array(zones.pareto_x_decision, name='pareto_x_decision', allow_nonfinite=True),
            'inlet_transition': _real(zones.pareto_y_trans_inlet, 'pareto_y_trans_inlet'),
            'outlet_transition': _real(zones.pareto_y_trans_outlet, 'pareto_y_trans_outlet'),
        }
        return _SigmoidInput('sigmoid', topology, base, explicit, kind, axis, regions, spatial_model, controls, None), zone_error
    return _ZonedInput('zoned', topology, base, explicit, kind, axis, regions, spatial_model), zone_error


def _copy_bytes(raw, shape=None, *, dtype=np.float64):
    result = np.frombuffer(raw, dtype=dtype).copy() if raw else np.empty(0, dtype=dtype)
    return result if shape is None else result.reshape(shape)


def _copy_grids(mapping, names, shape=None):
    return {name: _copy_bytes(mapping[name], shape) for name in names.split()}


def _copy_side(inlet, continuous):
    values = _copy_grids(inlet, 'cross_widths stream_widths row_permeability row_forchheimer '
                                'inlet_geometry outlet_geometry inlet_profile outlet_profile')
    if continuous:
        values.update(_copy_grids(inlet, 'permeability forchheimer', (inlet['cross_count'], inlet['stream_count'])))
    return SimpleNamespace(
        **values, port=host.port_2d_record(inlet['port']), velocity_m_s=inlet['velocity_m_s'],
        seed_permeability_m2=inlet['seed_permeability_m2'], seed_forchheimer_per_m=inlet['seed_forchheimer_per_m'],
        properties=inlet['properties'], drag=host.drag_evidence(inlet['drag']))


def _copy_metadata(result, accept_model):
    models, raw_evidence, notices = result.metadata()
    try:
        for index, (name, version, _side) in enumerate(models):
            accept_model(index, name, version)
    except StopIteration as problem:
        raise RuntimeError('generator raised StopIteration') from problem
    return host.model_evidence(raw_evidence), list(notices)


def _copy_case(result):
    snap = result.snapshot()
    shape, continuous, spatial = (snap['nx'], snap['ny']), snap['continuous'], snap['spatial']
    fields = {
        **_copy_grids(snap, 'dx dy x_edges y_edges x_breaks y_breaks'),
        **_copy_grids(snap, 'cell_length wall_thickness total_porosity solid_conductivity hydraulic_radius', shape),
        **{k: snap[k] for k in ('nx', 'ny', 'epsilon', 'epsilon_a', 'epsilon_b', 'area_density_per_m',
                                'hydraulic_diameter_m', 'uniform_solid_conductivity', 'hydraulic_radius_m',
                                'cell_length_m', 'wall_thickness_m', 'split_a')},
    }
    prepared = SimpleNamespace(**fields, co2_active=bool(snap['co2_active']),
                               property_geometry=list(snap['property_geometry']),
                               sides=[_copy_side(item, continuous) for item in snap['sides']])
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
                    region=host.zone_region_record(item['region']),
                    property_geometry=list(item['property_geometry']),
                    properties=list(item['properties']),
                )
                for item in snap['regions']
            ]
            case.region_hydraulic_radii_m = _copy_bytes(snap['region_hydraulic_radii_m'], (len(snap['regions']),))
    return case


def run_preparation(name, source, *, chi, allow, validate, policy, water_error, finish, load_table=None,
                    per_cell_hx_transfer=False, allow_nonuniform_cell_length=False, allow_coupled_lt_sensitivity=False):
    options = host.pack_options(
        chi_error=policy.chi_error, chi=chi, allow=allow,
        per_cell_hx_transfer=per_cell_hx_transfer,
        allow_nonuniform_cell_length=allow_nonuniform_cell_length,
        allow_coupled_lt_sensitivity=allow_coupled_lt_sensitivity,
    )
    with host.operation(name, source, options, validate, water_error, observe_range=policy.observe_range,
                        observe_notice=policy.observe_notice, observe_event=policy.observe_event,
                        chi_error=policy.chi_error, load_table=load_table) as result:
        return finish(tuple(result.capacities), tuple(result.speeds),
                      partial(_copy_case, result), partial(_copy_metadata, result))
