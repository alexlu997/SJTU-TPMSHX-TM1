"""Normalize a saved 2D case before the solver borrows its fields."""
from collections.abc import Mapping
import operator
import sys

import numpy as np

from tm1.data_types.compute_config import validate_enthalpy_algorithm
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.run_control.run_environment import require_f2_mode, run_environment
from .._native_values import TOPOLOGIES, _normalize_float64 as array, bounded_index, count, real_scalar
from ..preparation_host import validate_saved_resources

_FLUIDS = ('air', 'water', 'sco2', 'co2')
_ALGORITHMS = ('legacy_h_fou', 'temperature_fou', 'temperature_sou')
_SIZE_MAX = sys.maxsize * 2 + 1


def number(value):
    return real_scalar(value, allow_nonfinite=True)


def mesh_shape(case, module):
    """Check native mesh inputs before using their physical grid dimensions."""
    def aligned(a):
        return (isinstance(a, np.ndarray) and a.dtype == np.float64 and a.flags.c_contiguous
                and a.flags.aligned)

    grid = case.grid
    try:
        if (type(grid['dimension']) is not int or grid['dimension'] != 2 or grid['length_unit'] != 'm'
                or tuple(grid['axis_order']) != ('x', 'y')):
            return None
        widths = (grid['dx'], grid['dy'])
        edges = (grid['x_edges'], grid['y_edges'])
        thermal = case.parameters['thermal_geometry']
        if 'air_bulk_hv' in thermal and not (isinstance(thermal['air_bulk_hv'], Mapping) and not thermal['air_bulk_hv']):
            return None
        keys = ('A_0', 'D_h', 'epsilon')
        values = tuple(thermal['uniform'][key] for key in keys) + (thermal['split_A'],)
        if any(type(x) not in (float, np.float16, np.float32, np.float64) for x in values):
            return None
        fields = () if thermal['fields'] is None else tuple(thermal['fields'][key] for key in keys)
        sides = thermal['side_geometry']
        if sides is not None and set(sides) != {'A', 'B'}:
            return None
        side_values = () if sides is None else (sides['A'], sides['B'])
        if all(map(aligned, (*widths, *edges, *fields, *side_values))):
            if module.check_plane_mesh(widths, edges, tuple(map(float, values)), fields, side_values):
                return tuple(a.size for a in widths)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, AttributeError):
        pass
    return None


def experiment(settings):
    geometry, zones = settings['geometry'], settings['zones']
    domain = (geometry.L_dom_m, geometry.H_dom_m)
    if settings['solver'].Nz >= 2:
        domain += (geometry.Lz_m,)
    fluids = (settings['fluid_A'], settings['fluid_B'])
    return dict(topology=TOPOLOGIES.index(geometry.tpms),
        mode=(1 if zones.axis == 'continuous' else 2) if zones.enabled else 0,
        domain=tuple(map(number, domain)), cell=number(geometry.L_cell_mm), wall=number(geometry.t_wall_mm),
        delta=number(geometry.delta_levelset), fluids=tuple(_FLUIDS.index(f.type) for f in fluids),
        configured=tuple(f.mass_flow_kg_s is not None for f in fluids),
        velocity=tuple(number(f.u_mps) if f.mass_flow_kg_s is None else 0. for f in fluids))


def _flag(value):
    flag = operator.index(value)
    if flag not in (0, 1):
        raise ValueError('stage run option flags require 0 or 1')
    return bool(flag)


def request(cfg):
    """Keep optional values absent until the native stage selects defaults."""
    solver = cfg['compute_cfg']['solver']
    options = {}
    if solver.outer_tol_K is not None:
        options['outer_tol_K'] = number(solver.outer_tol_K)
    mode = solver.convergence_mode if solver.convergence_mode is not None else cfg.get('convergence_mode')
    mode = run_environment(cfg, 'TPMSHX_CONV_MODE', mode)
    if mode is not None:
        options['convergence_mode'] = require_f2_mode(mode)
    for key in ('mom_tol', 'mass_local_tol', 'mass_global_tol'):
        value = getattr(solver, key)
        if value is None:
            value = cfg.get(key)
        if value is not None:
            options[key] = float(reject_boolean(value))
    if solver.simple_velocity_relaxation is not None:
        options['simple_velocity_relaxation'] = number(solver.simple_velocity_relaxation)
    if cfg.get('T_s_init') is not None:
        options['solid_seed_K'] = number(cfg['T_s_init'])
    pressure = run_environment(cfg, 'TPMSHX_P_IN_SHOOT')
    if 'p_in_shooting' in cfg or pressure is not None:
        options['pressure_shooting'] = _flag(cfg.get('p_in_shooting', pressure == '1'))
    if 'envelope_mode' in cfg:
        options['envelope_mode'] = cfg['envelope_mode']
    tolerance = number(solver.enthalpy_temperature_tol_K)
    validate_enthalpy_algorithm(solver.enthalpy_algorithm, tolerance)
    energy = (_ALGORITHMS.index(solver.enthalpy_algorithm), tolerance)
    if solver.enthalpy_algorithm != 'temperature_sou':
        options['energy'] = energy
        return options
    for key in ('max_iter_simple', 'max_outer_ltne', 'ltne_enthalpy_outer', 'ltne_enthalpy_nsweep'):
        value = getattr(solver, key)
        if value is not None:
            options[key] = bounded_index(value, _SIZE_MAX, f'{key} is outside native size_t bounds')
    values = (solver.model_h_max_iterations, solver.model_h_temperature_tol_K, solver.model_h_q_relative_tol)
    if all(value is None for value in values):
        options['energy'] = energy
    else:
        limit, t_tol, q_tol = values
        if limit is not None and (type(limit) is not int or not 0 < limit <= _SIZE_MAX):
            raise ValueError('model_h_max_iterations must be a positive size_t integer')
        for key, value in [('model_h_temperature_tol_K', t_tol), ('model_h_q_relative_tol', q_tol)]:
            if value is not None and (not isinstance(reject_boolean(value), (int, float))
                                      or not np.isfinite(value) or value <= 0):
                raise ValueError(f'{key} must be finite and positive')
        options['model_h'] = (limit or 0, float(t_tol or 0.), float(q_tol or 0.))
    for key in ('ltne_enthalpy_omega', 'ltne_enthalpy_tol', 'ltne_enthalpy_coupled_energy_tol',
                'ltne_enthalpy_equation_energy_tol'):
        value = getattr(solver, key)
        if value is not None:
            options[key] = number(value)
    options['require_enthalpy_update_on_temperature'] = _flag(solver.require_enthalpy_update_on_temperature)
    return options


def _nu(settings):
    return (settings.mode == 'experimental',
            tuple(None if x is None else number(x) for x in (settings.alpha_D, settings.alpha_G)),
            settings.parameter_version, settings.source, settings.applicability)


def _ranges(rows):
    values = []
    for row in rows:
        if type(row['captured']) is not bool:
            raise ValueError('range evidence requires an explicit capture flag')
        shape = tuple(count(v) for v in row['shape'])
        record = dict(source=tuple(row['source']), shape=shape, bounds=tuple(map(number, row['bounds'])),
                      captured=row['captured'], **{k: row[k] for k in ('side', 'stage', 'layout', 'quantity', 'unit')})
        if row['captured']:
            record['counts'] = tuple(count(row[k]) for k in ('low', 'high', 'size', 'nonfinite'))
            if row['minimum'] is not None:
                for k in ('minimum', 'maximum'):
                    scalar, index = row[k]
                    record[k] = (number(scalar), int(np.ravel_multi_index(tuple(count(i) for i in index), shape)))
        values.append(record)
    return values


def _side(cfg, side, shape):
    settings = cfg['compute_cfg']
    flow, opening, port = cfg['flow_inputs'][side], cfg['boundary_openings'][side], cfg['cfg' + side]
    direction = count(port['dir'])
    cross, stream = shape[::-1] if direction in (0, 1) else shape
    for key in ('K_m2', 'cF_per_m'):
        if np.shape(flow[key]) != (stream,):
            raise ValueError(f'invalid prepared flow {side} {key}')
    for key in ('seed_K_m2', 'seed_cF_per_m'):
        if not np.isscalar(flow[key]):
            raise ValueError(f'invalid prepared flow {side} {key}')
    if cfg['z_axis'] == 'continuous':
        for key in ('K_field_m2', 'cF_field_per_m'):
            if np.shape(flow.get(key)) != (cross, stream):
                raise ValueError(f'invalid prepared local flow {side} {key}')
    axes = tuple(np.asarray(reject_boolean(flow[key])) for key in ('dx', 'dy'))
    if any(axis.ndim != 1 or axis.dtype.kind not in 'fiu' for axis in axes):
        raise ValueError(f'prepared flow {side} grid disagrees with the thermal grid')
    for key in ('in_geom_frac', 'out_geom_frac', 'in_profile_frac', 'out_profile_frac'):
        if np.ndim(opening[key]) != 1:
            raise ValueError(f'prepared Fluid {side} {key} disagrees with its grid and port geometry')
    bounds = []
    for end in ('in', 'out'):
        center = reject_boolean(port[end + '_ctr'])
        half = reject_boolean(port[end + '_w']) / 2
        bounds.extend((number(center - half), number(center + half)))
    props = cfg['static_properties'][side]
    drag = flow['metadata']
    return dict(fluid=_FLUIDS.index(cfg['fluid_' + side]), direction=count(cfg['dir_' + side]),
        grid_direction=direction, uniform=_flag(port.get('uniform_inlet_2d', False)), bounds=tuple(bounds),
        state=tuple(map(number, (cfg['T_in' + side], settings['fluid_' + side].P_in_Pa, cfg['u_' + side],
                                props['mu'], props['K_ff'] if cfg['za'] is None else 0.))),
        drag=tuple(map(number, (drag['scale_K'], drag['scale_F'], flow['seed_K_m2'], flow['seed_cF_per_m']))),
        axes=tuple(map(array, axes)), rows=(array(flow['K_m2']), array(flow['cF_per_m'])),
        local=tuple(None if key not in flow else array(flow[key]) for key in ('K_field_m2', 'cF_field_per_m')),
        openings=tuple(array(opening[k]) for k in ('in_geom_frac', 'out_geom_frac', 'in_profile_frac', 'out_profile_frac')))


def saved_case(case, cfg, prepared, spec):
    settings = cfg['compute_cfg']
    widths = (array(prepared['energy_dx']), array(prepared['energy_dy']))
    shape = tuple(a.size for a in widths)
    geometry = cfg['thermal_geometry']
    uniform, fields, sides = geometry['uniform'], geometry['fields'], geometry['side_geometry']
    canonical = ('L_field_m', 't_field_m', 'eps_arr', 'K_ss_arr', 'r_h_arr')
    design = {}
    for key, field in case.design_fields.items():
        if key not in canonical and not (isinstance(field, np.ndarray) and field.ndim == 2):
            continue
        if np.shape(field) != shape:
            raise ValueError(f'prepared design field {key} does not match the physical grid')
        design[key] = array(field)
    resources = validate_saved_resources(case, settings['sco2_nu'])
    return dict(widths=widths, design=design, topology=TOPOLOGIES.index(cfg['tpms_type']),
        mode=0 if cfg['za'] is None else 1 if cfg['z_axis'] == 'continuous' else 2,
        df_mode=('cfd_smooth', 'experimental').index(settings['df_mode']),
        delta=number(settings['geometry'].delta_levelset),
        geometry=tuple(map(number, (case.parameters['L_cell_m'], case.parameters['t_wall_m'],
            case.parameters['eps'], case.parameters['r_h'], uniform['A_0'], uniform['D_h'], geometry['split_A']))),
        lengths=(number(cfg['L']), number(cfg['H'])),
        fields=None if fields is None else (array(fields['A_0']), array(fields['D_h'])),
        side_geometry=None if sides is None else tuple(tuple(map(number, sides[k])) for k in 'AB'),
        conductivity=None if cfg['za'] is None else tuple(array(cfg['za']['K_ff' + k + '_arr']) for k in 'AB'),
        sides=tuple(_side(cfg, side, shape) for side in 'AB'),
        models=tuple((name, version, parameter, _nu(nu) if nu is not None else None)
                     for name, version, parameter, nu in resources),
        nu=_nu(settings['sco2_nu']), notices=tuple(case.metadata['notices']),
        ranges=_ranges(case.metadata.get('applicability_inputs', ())),
        inlet_recorded='applicability_inputs' in case.metadata, experiment=None if spec is None else experiment(spec))
