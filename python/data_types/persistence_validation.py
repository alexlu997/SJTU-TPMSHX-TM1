"""Physical schema checks at portable file trust boundaries."""
from collections.abc import Mapping

import numpy as np


def grid_axes(grid):
    dimension = grid.get('dimension')
    if dimension not in (2, 3) or grid.get('length_unit') != 'm':
        raise ValueError('persisted physical grid requires dimension 2/3 and length unit m')
    axes = tuple('xyz'[:dimension])
    if tuple(grid.get('axis_order', ())) != axes:
        raise ValueError('persisted physical grid axis order is invalid')
    return axes


def validate_grid(grid):
    shape = []
    for axis in grid_axes(grid):
        widths = np.asarray(grid['d' + axis])
        if widths.dtype.kind not in 'fiu' or widths.ndim != 1 or not len(widths) or not np.all(np.isfinite(widths) & (widths > 0)):
            raise ValueError(f'invalid {axis} grid widths')
        if not np.array_equal(np.r_[0., np.cumsum(widths)], grid[axis + '_edges']):
            raise ValueError(f'inconsistent {axis} grid edges')
        shape.append(len(widths))
    return tuple(shape)


def validate_axis_permutation(axis, side):
    solver_axes = (axis['cross1_real_axis'], axis['stream_real_axis'], axis['cross2_real_axis'])
    if (sorted(solver_axes) != [0, 1, 2]
            or tuple(axis['solver_to_real_perm']) != tuple(solver_axes.index(i) for i in range(3))):
        raise ValueError(f'prepared fluid {side} axis permutation disagrees with physical axes')


def validate_thermal_geometry(data, shape):
    def check_geometry(geometry, expected):
        for key in ('A_0', 'D_h', 'epsilon'):
            value = np.asarray(geometry[key])
            if value.shape != expected or not np.all(np.isfinite(value) & (value > 0)):
                raise ValueError(f'invalid prepared thermal geometry {key}')
            if key == 'epsilon' and not np.all(value < 1):
                raise ValueError('prepared thermal porosity must be below one')
    check_geometry(data['uniform'], ())
    if data['fields'] is not None:
        check_geometry(data['fields'], shape)
    split = data['split_A']
    if not np.isscalar(split) or not np.isfinite(split) or not 0 < split < 1:
        raise ValueError('invalid prepared thermal side split')
    sides = data['side_geometry']
    if sides is not None:
        if set(sides) != {'A', 'B'}:
            raise ValueError('prepared asymmetric geometry requires both sides')
        for values in sides.values():
            values = np.asarray(values)
            if values.shape != (4,) or not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError('invalid prepared asymmetric geometry')
    # Historical cases may contain these unused initial fields. New preparation
    # omits them; keep validating archived fields when they are present.
    for values in data.get('air_bulk_hv', {}).values():
        values = np.asarray(values)
        if values.shape != shape or not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError('invalid prepared bulk heat transfer field')


def _is_air_fluid(fluid):
    return isinstance(fluid, str) and fluid.strip().lower() == 'air'


def _check_fluid_sides(mapping):
    from tm1.data_types.compute_config import validate_air_inlet_pressure
    for side in ('A', 'B'):
        fluid = mapping.get('fluid_' + side)
        if not isinstance(fluid, Mapping):
            continue
        # Match ComputeConfig/FluidConfig decoding: omitted 'type' defaults to 'air'.
        fluid_type = fluid['type'] if 'type' in fluid else 'air'
        if _is_air_fluid(fluid_type):
            validate_air_inlet_pressure(fluid.get('P_in_Pa'), side=side, field=f'fluid_{side}.P_in_Pa')


def _check_quick_sides(mapping):
    from tm1.data_types.compute_config import validate_air_inlet_pressure
    for side, fluid_key, pressure_key in (('hot', 'hot_fluid', 'P_in_h'),
                                          ('cold', 'cold_fluid', 'P_in_c')):
        if _is_air_fluid(mapping.get(fluid_key)):
            validate_air_inlet_pressure(mapping.get(pressure_key), side=side, field=pressure_key)


def validate_case_air_pressures(case):
    """Reject saved cases whose executed parameters set air inlet pressure at or above the limit.

    ``config_snapshot`` is provenance only per the 2D, 3D, and Quick Design
    contracts and is not checked here.
    """
    from tm1.data_types.compute_config import validate_air_inlet_pressure
    parameters = getattr(case, 'parameters', None)
    if not isinstance(parameters, Mapping):
        return
    run_settings = parameters.get('run_settings')
    if isinstance(run_settings, Mapping):
        _check_fluid_sides(run_settings)
    for side in ('A', 'B'):
        if _is_air_fluid(parameters.get('fluid_type_' + side)):
            validate_air_inlet_pressure(
                parameters.get('P_in' + side), side=side, field=f'fluid_{side}.P_in_Pa')
    operating = parameters.get('operating_point')
    if isinstance(operating, Mapping):
        _check_quick_sides(operating)


def validate_case(case):
    shape = validate_grid(case.grid)
    validate_case_air_pressures(case)
    if "thermal_geometry" in case.parameters:
        validate_thermal_geometry(case.parameters["thermal_geometry"], shape)
    for key, value in case.design_fields.items():
        if isinstance(value, np.ndarray) and value.ndim and value.shape != shape:
            raise ValueError(f'design field {key} shape disagrees with grid')
    return case


def validate_result_declarations(result):
    """Reject contradictory declarations and return the known physical dimension."""
    dimension = result.grid.get('dimension', result.metadata.get('dimension'))
    if result.metadata.get('dimension', dimension) != dimension:
        raise ValueError('result metadata dimension disagrees with grid')
    if (dimension in (2, 3) and 'quantity_basis' in result.metadata
            and result.metadata['quantity_basis'] != {2: 'per_unit_depth', 3: 'total'}[dimension]):
        raise ValueError('result quantity_basis disagrees with physical dimension')
    mode_dimension = {'screening_2d': 2, 'screening_3d': 3, 'quick_design': 3}
    if mode_dimension.get(result.metadata.get('mode'), dimension) != dimension:
        raise ValueError('result mode dimension disagrees with grid')
    for side, evidence in result.pressure_evidence.items():
        if isinstance(evidence, Mapping) and 'unit' in evidence and evidence['unit'] != 'Pa':
            raise ValueError(f'pressure evidence {side} unit must be Pa')
    mass_units = {2: ('kg/(s m)', 'kg/(m s)'), 3: ('kg/s',)}.get(dimension)
    if (mass_units is not None and 'mass_unit' in result.boundary_fluxes
            and result.boundary_fluxes['mass_unit'] not in mass_units):
        raise ValueError(f'mass evidence unit must be one of {mass_units}')
    for key, metadata in result.field_metadata.items():
        name = key.removesuffix('_display')
        units = (('K',) if name in ('Ta', 'Tb', 'Ts') else
                 ('Pa',) if name.startswith('P_') else
                 ('m/s',) if name in ('ucA', 'vcA', 'wcA', 'ucB', 'vcB', 'wcB') else
                 ('W/(m3 K)', 'W/(m^3 K)') if name.startswith('h_v') else
                 ('W/(m K)',) if name in ('K_ss', 'K_ss_arr', 'K_ffA_arr', 'K_ffB_arr') else
                 ('1',) if name == 'eps_arr' else None)
        if units is not None and metadata.get('unit') not in units:
            raise ValueError(f'field {key} unit must be one of {units}')
    return dimension


def validate_result(result):
    shape = validate_grid(result.grid)
    validate_result_declarations(result)
    execution = result.run_status.get('execution')
    if execution not in ('completed', 'rejected'):
        raise ValueError('not a completed or explicitly rejected result archive')
    if execution == 'rejected' and (result.run_status.get('converged') is not False
                                    or not result.run_status.get('reason')
                                    or result.run_status.get('rejection_stage') not in ('pre_solve', 'initial_flow', 'hot_reseed', 'post_solve_envelope')):
        raise ValueError('rejected result requires a reason, stage and false convergence flag')
    if not isinstance(result.run_status.get('converged'), bool):
        raise ValueError('result requires an explicit numerical convergence flag')
    if set(result.fields) != set(result.field_metadata):
        raise ValueError('every field must have unit, axes and state metadata')
    for key, value in result.fields.items():
        metadata = result.field_metadata[key]
        if not metadata.get('unit') or not metadata.get('state') or metadata.get('location') != 'cell':
            raise ValueError(f'field {key} metadata is incomplete')
        if tuple(metadata.get('axes', ())) != tuple(result.grid['axis_order']):
            raise ValueError(f'field {key} axes disagree with grid')
        if np.shape(value) != shape:
            raise ValueError(f'field {key} shape disagrees with grid')
    return result
