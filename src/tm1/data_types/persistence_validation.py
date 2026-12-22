from collections.abc import Mapping
import hashlib
import math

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
    for values in data.get('air_bulk_hv', {}).values():
        values = np.asarray(values)
        if values.shape != shape or not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError('invalid prepared bulk heat transfer field')


def _is_air_fluid(fluid):
    return isinstance(fluid, str) and fluid.strip().lower() == 'air'


def validate_case_air_pressures(case):
    from tm1.data_types.compute_config import validate_air_inlet_pressure
    parameters = getattr(case, 'parameters', None)
    if not isinstance(parameters, Mapping):
        return
    run_settings = parameters.get('run_settings')
    if isinstance(run_settings, Mapping):
        for side in ('A', 'B'):
            fluid = run_settings.get('fluid_' + side)
            if isinstance(fluid, Mapping) and _is_air_fluid(fluid.get('type', 'air')):
                validate_air_inlet_pressure(fluid.get('P_in_Pa'), side=side, field=f'fluid_{side}.P_in_Pa')
    for side in ('A', 'B'):
        if _is_air_fluid(parameters.get('fluid_type_' + side)):
            validate_air_inlet_pressure(parameters.get('P_in' + side), side=side, field=f'fluid_{side}.P_in_Pa')
    operating = parameters.get('operating_point')
    if isinstance(operating, Mapping):
        for side, fk, pk in (('hot', 'hot_fluid', 'P_in_h'), ('cold', 'cold_fluid', 'P_in_c')):
            if _is_air_fluid(operating.get(fk)):
                validate_air_inlet_pressure(operating.get(pk), side=side, field=pk)


def forchheimer_scale_digest(values) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype='<f8').tobytes()).hexdigest()


def _is_real_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


_RULE_C_GEOM_APPS: dict[str, str] = {
    'graded-t-per-cell-rule-c': 'graded_t',
    'graded-l-per-cell-rule-c': 'graded_l',
    'graded-lt-sensitivity': 'graded_lt_sensitivity',
}


def _audit_study_rule_c_core(params, design, shape, *, grid_dimension=None, df_meta=None, allow_descriptors=False):
    params = params if isinstance(params, Mapping) else {}
    design = design if isinstance(design, Mapping) else {}
    df_app = params.get('df_application') if isinstance(params.get('df_application'), Mapping) else {}
    df_meta_map = df_meta if isinstance(df_meta, Mapping) else {}
    issues: list[str] = []

    extra_scale = sorted(k for k in design if isinstance(k, str) and k.startswith('forchheimer_scale_') and k != 'forchheimer_scale_A')
    if extra_scale:
        issues.append(f'unsupported per-cell Forchheimer scale keys: {extra_scale}')

    for flag in ('per_cell_hx_transfer', 'graded_t_study', 'graded_l_study', 'graded_lt_sensitivity_study'):
        if flag in params and type(params[flag]) is not bool:
            issues.append(f'prepared parameters.{flag} must be boolean')

    side_a = df_app.get('A') if isinstance(df_app.get('A'), Mapping) else None
    meta_a = df_meta_map.get('A') if isinstance(df_meta_map.get('A'), Mapping) else None
    study_kind = None
    if params.get('graded_t_study') is True:
        study_kind = 'graded_t'
    elif params.get('graded_l_study') is True:
        study_kind = 'graded_l'
    elif params.get('graded_lt_sensitivity_study') is True:
        study_kind = 'graded_lt_sensitivity'
    else:
        for src in (side_a, meta_a):
            if isinstance(src, Mapping) and src.get('geometry_application') in _RULE_C_GEOM_APPS:
                study_kind = _RULE_C_GEOM_APPS[src['geometry_application']]
                break

    layer_b = bool(
        params.get('per_cell_hx_transfer') is True
        or 'forchheimer_scale_A' in design
        or extra_scale
        or (isinstance(side_a, Mapping) and side_a.get('scale_F_mode') == 'field')
        or (isinstance(meta_a, Mapping) and meta_a.get('scale_F_mode') == 'field')
    )
    layer_a = study_kind is not None

    if 'forchheimer_scale_A' in design:
        raw = design['forchheimer_scale_A']
        is_desc = not isinstance(raw, np.ndarray) and type(raw).__name__ == 'ArrayDescriptor'
        if is_desc:
            if not allow_descriptors:
                issues.append('forchheimer_scale_A descriptor is not allowed here')
            elif shape is not None and tuple(getattr(raw, 'shape', ())) != tuple(shape):
                issues.append('forchheimer_scale_A shape disagrees with grid')
        else:
            arr = np.asarray(raw, dtype=np.float64)
            if shape is not None and arr.shape != tuple(shape):
                issues.append('forchheimer_scale_A shape disagrees with grid')
            elif not np.all(np.isfinite(arr) & (arr > 0)):
                issues.append('forchheimer_scale_A must be finite and positive')
        if grid_dimension == 2:
            issues.append('per-cell forchheimer_scale_A requires a 3D grid')

    return study_kind, layer_a, layer_b, issues


def audit_rule_c_provenance(params, design, shape, *, grid_dimension=None, df_meta=None, allow_descriptors=False, **_kwargs):
    _, layer_a, layer_b, issues = _audit_study_rule_c_core(
        params, design, shape, grid_dimension=grid_dimension, df_meta=df_meta, allow_descriptors=allow_descriptors
    )
    return layer_a, layer_b, issues


def validate_forchheimer_scale_field(case, shape):
    _, _, issues = audit_rule_c_provenance(
        getattr(case, 'parameters', None),
        getattr(case, 'design_fields', None),
        shape,
        grid_dimension=getattr(case, 'grid', {}).get('dimension'),
    )
    if issues:
        raise ValueError(issues[0])


def audit_study_rule_c(metadata, grid=None) -> tuple[str | None, bool, bool, list[str]]:
    meta = metadata if isinstance(metadata, Mapping) else {}
    params = meta.get('parameters') if isinstance(meta.get('parameters'), Mapping) else {}
    shape = None
    dim = grid.get('dimension') if isinstance(grid, Mapping) else meta.get('dimension')
    if isinstance(grid, Mapping):
        axes = grid.get('axis_order')
        if isinstance(axes, (list, tuple)) and all(('d' + str(a)) in grid for a in axes):
            shape = tuple(len(grid['d' + str(a)]) for a in axes)
    if shape is None and all(_is_real_number(params.get(k)) for k in ('Nx', 'Ny', 'Nz')):
        shape = (int(params['Nx']), int(params['Ny']), int(params['Nz']))
    return _audit_study_rule_c_core(params, meta.get('design_fields'), shape, grid_dimension=dim, df_meta=meta.get('df_metadata'))


def audit_result_rule_c(metadata, grid=None) -> tuple[bool, bool, list[str]]:
    _, layer_a, layer_b, issues = audit_study_rule_c(metadata, grid)
    return layer_a, layer_b, issues


def validate_case(case):
    shape = validate_grid(case.grid)
    validate_case_air_pressures(case)
    if 'thermal_geometry' in case.parameters:
        validate_thermal_geometry(case.parameters['thermal_geometry'], shape)
    for key, value in case.design_fields.items():
        if isinstance(value, np.ndarray) and value.ndim and value.shape != shape:
            raise ValueError(f'design field {key} shape disagrees with grid')
    validate_forchheimer_scale_field(case, shape)
    return case


def validate_result_declarations(result):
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


def validate_result(result, *, allow_descriptors: bool = False):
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
    meta = result.metadata if isinstance(result.metadata, Mapping) else {}
    _, _, issues = audit_rule_c_provenance(
        meta.get('parameters'), meta.get('design_fields'), shape,
        grid_dimension=result.grid.get('dimension'), df_meta=meta.get('df_metadata'),
        allow_descriptors=allow_descriptors,
    )
    if issues:
        raise ValueError(issues[0])
    return result
