from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
import numpy as np
from . import preparation_host as host
from ._native_preparation_3d import pack_input as pack_volume_input, run_preparation as run_volume_preparation
from ._native_values import count, geometry_topology, real_array, real_scalar

__all__ = ['pack_input', 'run_preparation', 'pack_volume_input', 'run_volume_preparation']
def _real(value, name): return real_scalar(value, name=name, allow_nonfinite=True)

@dataclass
class _UniformInput:
    family: str; topology: int; base: tuple; explicit_targets: tuple | None

@dataclass
class _ContinuousInput(_UniformInput):
    controls: tuple

@dataclass
class _ZonedInput(_UniformInput):
    kind: int; axis: int; regions: tuple; model: tuple

@dataclass
class _SigmoidInput(_ZonedInput):
    controls: tuple; lut: tuple | None

def pack_input(config, targets, inlet_speed, spatial_rows):
    geom = config.geometry
    topology, sides = geometry_topology(geom.tpms), []
    for side in 'AB':
        fluid, port = getattr(config, 'fluid_' + side), getattr(config, 'bc_' + side)
        p = f'fluid_{side}.'
        windows = tuple(_real(getattr(port, n), f'bc_{side}.{n}') for n in ('in_ctr', 'in_w', 'out_ctr', 'out_w'))
        sides.append((
            host.FLUIDS.index(fluid.type), _real(inlet_speed(fluid), p + 'u_mps'),
            _real(fluid.T_in_K, p + 'T_in_K'), _real(fluid.P_in_Pa, p + 'P_in_Pa'),
            (count(port.dir, name=f'bc_{side}.dir'), *windows, bool(port.uniform_inlet_2d)),
            None if fluid.mass_flow_kg_s is None else _real(fluid.mass_flow_kg_s, p + 'mass_flow_kg_s')))
    base = (
        _real(geom.L_dom_m, 'geometry.L_dom_m'), _real(geom.H_dom_m, 'geometry.H_dom_m'),
        count(config.solver.Nx, name='solver.Nx'), count(config.solver.Ny, name='solver.Ny'),
        bool(config.flags.port_wall_refine), topology,
        _real(geom.L_cell_mm, 'geometry.L_cell_mm'), _real(geom.t_wall_mm, 'geometry.t_wall_mm'),
        _real(geom.k_s_W_mK, 'geometry.k_s_W_mK'), _real(geom.delta_levelset, 'geometry.delta_levelset'),
        tuple(sides), None if geom.Lz_m is None else _real(geom.Lz_m, 'geometry.Lz_m'),
        int(config.zones.enabled), int(config.df_mode == 'experimental'), host.pack_nu(config.sco2_nu))
    explicit = None if targets is None else tuple(_real(targets[i], f'mass_flow_{s}_kg_s') for i, s in enumerate('AB'))
    if config.zones.enabled and config.zones.axis == 'continuous':
        spec = config.zones.config
        controls = (
            count(spec['n_ctrl_x'], name='n_ctrl_x'), count(spec['n_ctrl_y'], name='n_ctrl_y'),
            count(spec['spline_order'], name='spline_order'), bool(spec['symmetric_y']),
            tuple(_real(v, 'L_bounds') for v in spec['L_bounds']),
            tuple(_real(v, 't_bounds') for v in spec['t_bounds']),
            real_array(spec['x_decision'], name='x_decision', allow_nonfinite=True))
        return _ContinuousInput('continuous', topology, base, explicit, controls), None
    if config.zones.enabled: return _spatial_input(config, topology, base, explicit, spatial_rows)
    return _UniformInput('uniform', topology, base, explicit), None
def _spatial_input(config, topology, base, explicit, spatial_rows):
    zones = config.zones
    model, rows, sigmoid, zone_error = spatial_rows(config)
    regions = tuple((name, tuple(_real(v, 'zone bounds') for v in bounds),
                     _real(cell, 'zone L_mm'), _real(wall, 'zone t_mm')) for name, bounds, cell, wall in rows)
    base, kind, axis = (*base[:12], 2, *base[13:]), int(zones.axis == 'grid'), int(zones.axis == 'y')
    spatial_model = (_real(model['k_s'], 'k_s'), bool(config.extrap.allow), bool(sigmoid))
    if sigmoid:
        controls = (real_array(zones.pareto_x_decision, name='pareto_x_decision', allow_nonfinite=True),
                    _real(zones.pareto_y_trans_inlet, 'pareto_y_trans_inlet'),
                    _real(zones.pareto_y_trans_outlet, 'pareto_y_trans_outlet'))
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
    if continuous: values.update(_copy_grids(inlet, 'permeability forchheimer', (inlet['cross_count'], inlet['stream_count'])))
    return SimpleNamespace(
        **values, port=host.port_2d_record(inlet['port']), velocity_m_s=inlet['velocity_m_s'],
        seed_permeability_m2=inlet['seed_permeability_m2'], seed_forchheimer_per_m=inlet['seed_forchheimer_per_m'],
        properties=inlet['properties'], drag=host.drag_evidence(inlet['drag']))
def _copy_metadata(result, accept_model):
    models, raw_evidence, notices = result.metadata()
    try:
        for index, (name, version, _side) in enumerate(models): accept_model(index, name, version)
    except StopIteration as problem: raise RuntimeError('generator raised StopIteration') from problem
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
            case.regions = [SimpleNamespace(region=host.zone_region_record(r), property_geometry=list(pg), properties=list(pr))
                            for r, pg, pr in snap['regions']]
            case.region_hydraulic_radii_m = _copy_bytes(snap['region_hydraulic_radii_m'], (len(snap['regions']),))
    return case
def run_preparation(name, source, *, chi, allow, validate, policy, water_error, finish, load_table=None,
                    per_cell_hx_transfer=False, allow_nonuniform_cell_length=False, allow_coupled_lt_sensitivity=False):
    options = (2 if policy.chi_error is not None else int(chi is not None), bool(allow), 0. if chi is None else float(chi))
    if allow_coupled_lt_sensitivity: options = (*options, bool(per_cell_hx_transfer), bool(allow_nonuniform_cell_length), True)
    elif allow_nonuniform_cell_length: options = (*options, bool(per_cell_hx_transfer), True)
    elif per_cell_hx_transfer: options = (*options, True)
    with host.operation(name, source, options, validate, water_error, observe_range=policy.observe_range,
                        observe_notice=policy.observe_notice, observe_event=policy.observe_event,
                        chi_error=policy.chi_error, load_table=load_table) as result:
        return finish(tuple(result.capacities), tuple(result.speeds),
                      partial(_copy_case, result), partial(_copy_metadata, result))
