"""Physical schema checks at portable file trust boundaries."""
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


def forchheimer_scale_digest(values) -> str:
    """Return the little-endian float64 SHA-256 digest of a per-cell scale field."""
    return hashlib.sha256(np.ascontiguousarray(values, dtype='<f8').tobytes()).hexdigest()


def _is_real_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _hx_df_rules():
    from tm1.model_configs.model_parameters import load_preparation_df_parameters
    hx = load_preparation_df_parameters()['hx']
    return (
        float(hx['sf']['water']['Gyroid']),
        float(hx['geometry_absolute_tolerance_mm']),
        str(hx['gyroid_air_calibration']['version']),
        'water-air-hx-7-6',
        float(hx['geometry_mm'][0]),
        float(hx['geometry_mm'][1]),
    )


_MISSING = object()

_RULE_C_GEOM_APPS: dict[str, str] = {
    'graded-t-per-cell-rule-c': 'graded_t',
    'graded-l-per-cell-rule-c': 'graded_l',
    'graded-lt-sensitivity': 'graded_lt_sensitivity',
}
_EXPECTED_GEOM_APP: dict[str, str] = {
    'graded_t': 'graded-t-per-cell-rule-c',
    'graded_l': 'graded-l-per-cell-rule-c',
    'graded_lt_sensitivity': 'graded-lt-sensitivity',
}


def _check_hx_source_mapping(src, expected_campaign: str, label: str, issues: list[str]) -> bool:
    if not isinstance(src, Mapping):
        return False
    scope = src.get('scope')
    campaign = src.get('campaign')
    if scope != 'HX-effective':
        issues.append(f'{label} requires scope="HX-effective"')
    if campaign != expected_campaign:
        issues.append(f'{label} requires campaign={expected_campaign!r}')
    return scope == 'HX-effective' and campaign == expected_campaign


def _is_array_descriptor(value) -> bool:
    return (not isinstance(value, np.ndarray) and type(value).__name__ == 'ArrayDescriptor'
            and hasattr(value, 'shape') and hasattr(value, 'dtype'))


def _parse_bounds_mapping(value, *, allow_unordered: bool = False) -> tuple[float, float] | None:
    """Parse a required {min, max} float summary mapping; reject scalars, booleans, and None."""
    if not isinstance(value, Mapping):
        return None
    lo, hi = value.get('min'), value.get('max')
    if not (_is_real_number(lo) and _is_real_number(hi)):
        return None
    flo, fhi = float(lo), float(hi)
    if not allow_unordered and flo > fhi:
        return None
    return flo, fhi


def _bounds_close(a: tuple[float, float], b: tuple[float, float], *, rel_tol: float = 1e-12, abs_tol: float = 1e-15) -> bool:
    return (
        math.isclose(a[0], b[0], rel_tol=rel_tol, abs_tol=abs_tol)
        and math.isclose(a[1], b[1], rel_tol=rel_tol, abs_tol=abs_tol)
    )


def _check_unit_scale(src, key: str, label: str, issues: list[str], *, required: bool = False) -> None:
    if not isinstance(src, Mapping):
        return
    if key not in src:
        if required:
            issues.append(f'{label}.{key} must equal 1.0')
        return
    val = src.get(key)
    if not (_is_real_number(val) and math.isclose(float(val), 1.0, rel_tol=0.0, abs_tol=1e-15)):
        issues.append(f'{label}.{key} must equal 1.0')


def _check_unit_scale_k(src, label: str, issues: list[str], *, required: bool = False) -> None:
    _check_unit_scale(src, 'scale_K', label, issues, required=required)


def _check_unit_scale_f(src, label: str, issues: list[str], *, required: bool = False) -> None:
    _check_unit_scale(src, 'scale_F', label, issues, required=required)


def _extract_grid_widths(grid, params, shape) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return physical (dx, dy, dz) width vectors from grid or prepared.axes.A."""
    if isinstance(grid, Mapping) and all(('d' + axis) in grid for axis in ('x', 'y', 'z')):
        widths = tuple(np.asarray(grid['d' + axis], dtype=np.float64) for axis in ('x', 'y', 'z'))
        if (all(w.ndim == 1 and w.size > 0 and np.all(np.isfinite(w) & (w > 0)) for w in widths)
                and (shape is None or tuple(w.size for w in widths) == shape)):
            return widths[0], widths[1], widths[2]
    prepared = params.get('prepared') if isinstance(params, Mapping) else None
    axes_map = prepared.get('axes') if isinstance(prepared, Mapping) else None
    axis_a = axes_map.get('A') if isinstance(axes_map, Mapping) else None
    if isinstance(axis_a, Mapping):
        slots: list[np.ndarray | None] = [None, None, None]
        for key, idx_key in (('dstream', 'stream_real_axis'), ('dcross1', 'cross1_real_axis'), ('dcross2', 'cross2_real_axis')):
            idx = axis_a.get(idx_key)
            raw_w = axis_a.get(key)
            if type(idx) is int and 0 <= idx < 3 and raw_w is not None:
                arr_w = np.asarray(raw_w, dtype=np.float64)
                if arr_w.ndim == 1 and arr_w.size > 0 and np.all(np.isfinite(arr_w) & (arr_w > 0)):
                    slots[idx] = arr_w
        if slots[0] is not None and slots[1] is not None and slots[2] is not None:
            if shape is None or (slots[0].size, slots[1].size, slots[2].size) == shape:
                return slots[0], slots[1], slots[2]
    return None


def _audit_study_rule_c_core(
    params,
    design,
    shape,
    *,
    grid_dimension,
    df_meta=_MISSING,
    diag_df_meta=_MISSING,
    effective_settings=_MISSING,
    execution_record=_MISSING,
    input_resolution=_MISSING,
    config_snapshot=None,
    grid=None,
    allow_descriptors: bool = False,
    strict_case: bool = False,
    is_result: bool = False,
    is_completed: bool = True,
) -> tuple[str | None, bool, bool, list[str]]:
    """Audit Layer A (graded study) and Layer B (per-cell Rule C) provenance invariants."""
    raw_params = params
    params = raw_params if isinstance(raw_params, Mapping) else {}
    design = design if isinstance(design, Mapping) else {}
    raw_df_app = params.get('df_application')
    df_app = raw_df_app if isinstance(raw_df_app, Mapping) else {}
    raw_df_meta = None if df_meta is _MISSING else df_meta
    df_meta_map = raw_df_meta if isinstance(raw_df_meta, Mapping) else {}
    raw_diag_df_meta = None if diag_df_meta is _MISSING else diag_df_meta
    diag_df_meta_map = raw_diag_df_meta if isinstance(raw_diag_df_meta, Mapping) else {}
    eff_map = effective_settings if isinstance(effective_settings, Mapping) else None
    raw_eff_flow = eff_map.get('flow') if eff_map is not None else None
    eff_flow = raw_eff_flow if isinstance(raw_eff_flow, Mapping) else None
    raw_eff_sides = eff_flow.get('sides') if eff_flow is not None else None
    eff_sides = raw_eff_sides if isinstance(raw_eff_sides, Mapping) else {}
    has_eff_study = eff_map is not None and ('study_execution' in eff_map)
    eff_study = eff_map.get('study_execution') if has_eff_study else None
    issues: list[str] = []

    snap_flags = None
    if isinstance(config_snapshot, Mapping) and 'flags' in config_snapshot:
        raw_snap_flags = config_snapshot['flags']
        if isinstance(raw_snap_flags, Mapping):
            snap_flags = raw_snap_flags
        else:
            issues.append('config_snapshot.flags must be a mapping when present')
    # R3-H1: preserve explicit key presence so explicit None/non-mapping parent rows never bypass validation.
    if is_result and effective_settings is not _MISSING and not isinstance(effective_settings, Mapping):
        issues.append('effective_settings must be a mapping when present')
    if is_result and df_meta is not _MISSING and not isinstance(df_meta, Mapping):
        issues.append('df_metadata must be a mapping when present')
    if is_result and diag_df_meta is not _MISSING and not isinstance(diag_df_meta, Mapping):
        issues.append('diagnostics.df_metadata must be a mapping when present')

    extra_scale_keys = sorted(
        key for key in design
        if isinstance(key, str) and key.startswith('forchheimer_scale_') and key != 'forchheimer_scale_A'
    )
    if extra_scale_keys:
        issues.append(f'unsupported per-cell Forchheimer scale keys: {extra_scale_keys}')

    raw_per_cell = params.get('per_cell_hx_transfer', False)
    if type(raw_per_cell) is not bool:
        issues.append('prepared parameters.per_cell_hx_transfer must be boolean')
    raw_graded_t = params.get('graded_t_study', False)
    if type(raw_graded_t) is not bool:
        issues.append('prepared parameters.graded_t_study must be boolean')
    raw_graded_l = params.get('graded_l_study', False)
    if type(raw_graded_l) is not bool:
        issues.append('prepared parameters.graded_l_study must be boolean')
    raw_graded_lt = params.get('graded_lt_sensitivity_study', False)
    if type(raw_graded_lt) is not bool:
        issues.append('prepared parameters.graded_lt_sensitivity_study must be boolean')

    snap_per_cell = False
    snap_any_study = False
    if snap_flags is not None:
        for flag_key in ('per_cell_hx_transfer', 'graded_t_study', 'graded_l_study', 'graded_lt_sensitivity_study'):
            if flag_key in snap_flags and type(snap_flags[flag_key]) is not bool:
                issues.append(f'config_snapshot.flags.{flag_key} must be boolean')
        snap_per_cell = snap_flags.get('per_cell_hx_transfer') is True
        snap_any_study = any(
            snap_flags.get(k) is True
            for k in ('per_cell_hx_transfer', 'graded_t_study', 'graded_l_study', 'graded_lt_sensitivity_study')
        )

    for side in ('A', 'B'):
        for src in (df_app.get(side), df_meta_map.get(side), diag_df_meta_map.get(side), eff_sides.get(side)):
            if not isinstance(src, Mapping):
                continue
            mode = src.get('scale_F_mode')
            if mode is not None and mode not in ('scalar', 'field'):
                issues.append(f'unknown scale_F_mode {mode!r} for side {side}')
            if side == 'B' and mode == 'field':
                issues.append('per-cell forchheimer_scale_field is supported only on side A')
            if mode != 'field' and 'scale_F' in src and src['scale_F'] is None:
                issues.append(f'scalar scale_F_mode for side {side} requires numeric scale_F')

    side_a = df_app.get('A') if isinstance(df_app.get('A'), Mapping) else None
    side_b = df_app.get('B') if isinstance(df_app.get('B'), Mapping) else None
    meta_a = df_meta_map.get('A') if isinstance(df_meta_map.get('A'), Mapping) else None
    meta_b = df_meta_map.get('B') if isinstance(df_meta_map.get('B'), Mapping) else None
    diag_a = diag_df_meta_map.get('A') if isinstance(diag_df_meta_map.get('A'), Mapping) else None
    diag_b = diag_df_meta_map.get('B') if isinstance(diag_df_meta_map.get('B'), Mapping) else None
    eff_a = eff_sides.get('A') if isinstance(eff_sides.get('A'), Mapping) else None
    eff_b = eff_sides.get('B') if isinstance(eff_sides.get('B'), Mapping) else None

    eff_study_per_cell = isinstance(eff_study, Mapping) and eff_study.get('per_cell_hx_transfer') is True
    layer_b = (
        ('per_cell_hx_transfer' in params and raw_per_cell is not False)
        or snap_per_cell
        or eff_study_per_cell
        or 'forchheimer_scale_A' in design
        or bool(extra_scale_keys)
        or any(
            isinstance(src, Mapping) and src.get('scale_F_mode') == 'field'
            for src in (side_a, side_b, meta_a, meta_b, diag_a, diag_b, eff_a, eff_b)
        )
        or any(
            isinstance(src, Mapping) and src.get('geometry_application') in _RULE_C_GEOM_APPS
            for src in (side_a, meta_a, diag_a)
        )
    )
    variant_entries = [
        (label, src['sensitivity_variant'])
        for label, src in (
            ('df_application.A', side_a),
            ('df_application.B', side_b),
            ('df_metadata.A', meta_a),
            ('df_metadata.B', meta_b),
            ('diagnostics.df_metadata.A', diag_a),
            ('diagnostics.df_metadata.B', diag_b),
            ('effective_settings.study_execution', eff_study),
            ('effective_settings.flow.sides.A', eff_a),
            ('effective_settings.flow.sides.B', eff_b),
        )
        if isinstance(src, Mapping) and 'sensitivity_variant' in src
    ]
    layer_a = (
        ('graded_t_study' in params and raw_graded_t is not False)
        or ('graded_l_study' in params and raw_graded_l is not False)
        or ('graded_lt_sensitivity_study' in params and raw_graded_lt is not False)
        or ('study_reference_geometry_mm' in params)
        or snap_any_study
        or has_eff_study
        or bool(variant_entries)
        or layer_b
    )
    if not layer_a:
        return None, False, False, issues

    water_gyroid_sf, geom_tol_mm, air_campaign, water_campaign, hx_l_mm, hx_t_mm = _hx_df_rules()

    active_kinds = [
        kind for kind, enabled in (
            ('graded_t', raw_graded_t is True),
            ('graded_l', raw_graded_l is True),
            ('graded_lt_sensitivity', raw_graded_lt is True),
        )
        if enabled
    ]
    if len(active_kinds) == 1:
        study_kind = active_kinds[0]
    elif len(active_kinds) > 1:
        issues.append('graded study flags are mutually exclusive')
        study_kind = (
            'graded_lt_sensitivity' if 'graded_lt_sensitivity' in active_kinds
            else 'graded_l' if 'graded_l' in active_kinds
            else 'graded_t'
        )
    else:
        issues.append(
            'graded study and per_cell_hx_transfer require graded_t_study=True, '
            'graded_l_study=True, or graded_lt_sensitivity_study=True'
        )
        inferred = None
        if isinstance(eff_study, Mapping) and eff_study.get('study_mode') in _EXPECTED_GEOM_APP:
            inferred = str(eff_study['study_mode'])
        if inferred is None and snap_flags is not None:
            for k, m in (('graded_lt_sensitivity_study', 'graded_lt_sensitivity'),
                         ('graded_l_study', 'graded_l'), ('graded_t_study', 'graded_t')):
                if snap_flags.get(k) is True:
                    inferred = m
                    break
        if inferred is None:
            inferred = next(
                (
                    _RULE_C_GEOM_APPS[src['geometry_application']]
                    for src in (side_a, meta_a, diag_a)
                    if isinstance(src, Mapping) and src.get('geometry_application') in _RULE_C_GEOM_APPS
                ),
                None,
            )
        study_kind = inferred or 'graded_t'

    # H1 / R2-H1: cross-check CaseData config_snapshot.flags against parameters (reject contradictions only).
    if snap_flags is not None:
        for flag_key, param_val in (
            ('per_cell_hx_transfer', raw_per_cell),
            ('graded_t_study', raw_graded_t),
            ('graded_l_study', raw_graded_l),
            ('graded_lt_sensitivity_study', raw_graded_lt),
        ):
            snap_val = snap_flags.get(flag_key, False)
            if type(snap_val) is bool and type(param_val) is bool and snap_val is not param_val:
                issues.append(f'config_snapshot.flags.{flag_key} disagrees with parameters.{flag_key}')

    # H1 / R2-H1: require and cross-check FieldResult effective_settings.study_execution against parameters.
    if is_result and is_completed:
        if eff_map is None:
            issues.append('completed graded study results require effective_settings mapping')
        elif not has_eff_study or not isinstance(eff_study, Mapping):
            issues.append('effective_settings.study_execution must be a mapping for graded study results')
        else:
            if eff_study.get('study_mode') != study_kind:
                issues.append('effective_settings.study_execution.study_mode disagrees with parameters')
            eff_pc = eff_study.get('per_cell_hx_transfer')
            if type(eff_pc) is not bool or eff_pc is not layer_b or (type(raw_per_cell) is bool and eff_pc is not raw_per_cell):
                issues.append('effective_settings.study_execution.per_cell_hx_transfer disagrees with parameters')
            if eff_study.get('df_mode') != params.get('df_mode'):
                issues.append('effective_settings.study_execution.df_mode disagrees with parameters')
    elif has_eff_study and not isinstance(eff_study, Mapping):
        issues.append('effective_settings.study_execution must be a mapping')

    # R2-M2 / R3-L1: reject corrupted parent containers and detect dual-side execution evidence.
    if raw_df_app is not None and not isinstance(raw_df_app, Mapping):
        issues.append('parameters.df_application must be a mapping')
    elif isinstance(raw_df_app, Mapping):
        for s in ('A', 'B'):
            if s in raw_df_app and raw_df_app[s] is not None and not isinstance(raw_df_app[s], Mapping):
                issues.append(f'df_application.{s} must be a mapping')
    exec_sides = (
        execution_record.get('sides')
        if isinstance(execution_record, Mapping) and isinstance(execution_record.get('sides'), Mapping)
        else None
    )
    exec_b_solved = (
        isinstance(exec_sides.get('B'), Mapping) and exec_sides['B'].get('solved') is True
        if exec_sides is not None
        else False
    )
    active_sides = input_resolution.get('active_sides') if isinstance(input_resolution, Mapping) else None
    input_has_b = isinstance(active_sides, (list, tuple)) and 'B' in active_sides
    eff_b_solved = isinstance(eff_b, Mapping) and eff_b.get('solved') is True
    dual_side_result = (
        layer_b
        or (params.get('fluid_B_cfg') is not None)
        or isinstance(meta_b, Mapping)
        or isinstance(diag_b, Mapping)
        or eff_b_solved
        or exec_b_solved
        or input_has_b
    )
    expected_sides = ('A', 'B') if dual_side_result else ('A',)
    if is_result and is_completed:
        if eff_map is not None:
            if eff_flow is None:
                issues.append('completed graded study results require effective_settings.flow mapping')
            elif not isinstance(raw_eff_sides, Mapping):
                issues.append('completed graded study results require effective_settings.flow.sides mapping')
            else:
                for s in expected_sides:
                    s_row = raw_eff_sides.get(s)
                    if not isinstance(s_row, Mapping):
                        issues.append(f'effective_settings.flow.sides.{s} must be a mapping')
                    elif s_row.get('solved') is not True:
                        issues.append(f'effective_settings.flow.sides.{s} must be solved')
                for s in ('A', 'B'):
                    if s not in expected_sides and s in raw_eff_sides and raw_eff_sides[s] is not None and not isinstance(raw_eff_sides[s], Mapping):
                        issues.append(f'effective_settings.flow.sides.{s} must be a mapping')
        if not isinstance(raw_df_meta, Mapping):
            issues.append('completed graded study results require df_metadata mapping')
        else:
            for s in expected_sides:
                if not isinstance(raw_df_meta.get(s), Mapping):
                    issues.append(f'df_metadata.{s} must be a mapping')
            for s in ('A', 'B'):
                if s not in expected_sides and s in raw_df_meta and raw_df_meta[s] is not None and not isinstance(raw_df_meta[s], Mapping):
                    issues.append(f'df_metadata.{s} must be a mapping')
        if not isinstance(raw_diag_df_meta, Mapping):
            issues.append('completed graded study results require diagnostics.df_metadata mapping')
        else:
            for s in expected_sides:
                if not isinstance(raw_diag_df_meta.get(s), Mapping):
                    issues.append(f'diagnostics.df_metadata.{s} must be a mapping')
            for s in ('A', 'B'):
                if s not in expected_sides and s in raw_diag_df_meta and raw_diag_df_meta[s] is not None and not isinstance(raw_diag_df_meta[s], Mapping):
                    issues.append(f'diagnostics.df_metadata.{s} must be a mapping')

    study_label = {
        'graded_t': 'graded_t_study',
        'graded_l': 'graded_l_study',
        'graded_lt_sensitivity': 'graded_lt_sensitivity_study',
    }[study_kind]

    # Layer A: explicit graded study invariants (covers both cfd_smooth and Rule C).
    if (shape is not None and len(shape) != 3) or (grid_dimension is not None and grid_dimension != 3):
        issues.append(f'{study_label} requires a 3D case or result')
    if not isinstance(params.get('continuous_field'), Mapping):
        issues.append(f'{study_label} requires continuous_field parameters')
    if params.get('delta_levelset', 0.0) != 0.0 or params.get('zone_grid_cells'):
        issues.append(f'{study_label} requires delta_levelset=0 and no discrete zone_grid_cells')

    # M1 / R3-M1: strict df_mode and allowed topology on ALL study modes (header/descriptor and full paths).
    expected_df_mode = 'experimental' if layer_b else 'cfd_smooth'
    if params.get('df_mode') != expected_df_mode:
        issues.append(f'{study_label} requires parameters.df_mode={expected_df_mode!r}')
    allowed_tpms = ('Gyroid',) if (layer_b or study_kind in ('graded_l', 'graded_lt_sensitivity')) else ('Gyroid', 'Diamond')
    tpms_type = params.get('tpms_type')
    if not isinstance(tpms_type, str) or tpms_type not in allowed_tpms:
        issues.append(f'{study_label} requires parameters.tpms_type in {allowed_tpms!r}')
    if study_kind in ('graded_l', 'graded_lt_sensitivity'):
        if (params.get('tpms_type') != 'Gyroid'
                or params.get('fluid_type_A') != 'air'
                or params.get('fluid_type_B') != 'water'):
            issues.append(f'{study_label} requires Gyroid with air (A) and water (B)')

    from tm1.data_types.compute_config import (
        graded_l_mean_cell_mm,
        graded_t_mean_wall_mm,
        validate_continuous_field_spec,
        validate_uniform_graded_l_mm,
        validate_uniform_graded_t_mm,
    )

    # M2: validate continuous_field layout, bounds, and every control against [4, 8] x [0.3, 0.6] mm.
    cf = params.get('continuous_field')
    if isinstance(cf, Mapping):
        cf_err = validate_continuous_field_spec(cf, is_3d=True)
        if cf_err is not None:
            issues.append(cf_err)

    # L1 + M2: evaluate control tolerances in raw mm from study_reference_geometry_mm, checking SI separately.
    l_cell_m = params.get('L_cell_m')
    t_wall_m = params.get('t_wall_m')
    raw_study_ref = params.get('study_reference_geometry_mm')
    valid_study_ref = (
        isinstance(raw_study_ref, (list, tuple))
        and len(raw_study_ref) == 2
        and all(_is_real_number(v) for v in raw_study_ref)
    )
    if study_kind in ('graded_l', 'graded_lt_sensitivity') and 'study_reference_geometry_mm' not in params:
        issues.append(f'{study_label} requires parameters.study_reference_geometry_mm')
    elif 'study_reference_geometry_mm' in params and not valid_study_ref:
        issues.append('study_reference_geometry_mm must be a two-element finite [L_mm, t_mm] pair')

    if not _is_real_number(l_cell_m):
        issues.append(f'{study_label} requires finite L_cell_m')
    if not _is_real_number(t_wall_m):
        issues.append(f'{study_label} requires finite t_wall_m')

    ref_l_mm = float(raw_study_ref[0]) if valid_study_ref else (float(l_cell_m) * 1e3 if _is_real_number(l_cell_m) else None)
    ref_t_mm = float(raw_study_ref[1]) if valid_study_ref else (float(t_wall_m) * 1e3 if _is_real_number(t_wall_m) else None)

    if valid_study_ref and _is_real_number(l_cell_m) and ref_l_mm is not None:
        if not math.isclose(float(l_cell_m), ref_l_mm * 1e-3, rel_tol=1e-15, abs_tol=1e-18):
            issues.append('L_cell_m disagrees with study_reference_geometry_mm[0] / mean(L_ctrl)')
    if valid_study_ref and _is_real_number(t_wall_m) and ref_t_mm is not None:
        if not math.isclose(float(t_wall_m), ref_t_mm * 1e-3, rel_tol=1e-15, abs_tol=1e-18):
            issues.append('t_wall_m disagrees with study_reference_geometry_mm[1] / mean(t_ctrl)')

    if study_kind == 'graded_t':
        if ref_l_mm is not None:
            l_err = validate_uniform_graded_l_mm(cf, ref_l_mm, geom_tol_mm)
            if l_err is not None:
                issues.append(l_err)
        mean_t_mm = graded_t_mean_wall_mm(cf)
        if mean_t_mm is None or ref_t_mm is None or abs(ref_t_mm - mean_t_mm) > geom_tol_mm:
            issues.append('graded_t_study requires t_wall_m matching mean(t_ctrl)')
    elif study_kind == 'graded_l':
        if ref_t_mm is not None:
            t_err = validate_uniform_graded_t_mm(cf, ref_t_mm, geom_tol_mm)
            if t_err is not None:
                issues.append(t_err)
        mean_l_mm = graded_l_mean_cell_mm(cf)
        if mean_l_mm is None or ref_l_mm is None or abs(ref_l_mm - mean_l_mm) > geom_tol_mm:
            issues.append('graded_l_study requires L_cell_m matching mean(L_ctrl)')
    else:
        mean_l_mm = graded_l_mean_cell_mm(cf)
        mean_t_mm = graded_t_mean_wall_mm(cf)
        if mean_l_mm is None or ref_l_mm is None or abs(ref_l_mm - mean_l_mm) > geom_tol_mm:
            issues.append('graded_lt_sensitivity_study requires L_cell_m matching mean(L_ctrl)')
        if mean_t_mm is None or ref_t_mm is None or abs(ref_t_mm - mean_t_mm) > geom_tol_mm:
            issues.append('graded_lt_sensitivity_study requires t_wall_m matching mean(t_ctrl)')
        if not layer_b:
            issues.append('graded_lt_sensitivity_study requires per_cell_hx_transfer=True')

    # M3: require L_field_m and t_field_m float 3D grid fields on BOTH Layer A and Layer B
    # across BOTH descriptor (allow_descriptors=True) and loaded-array paths.
    def _required_3d_field(key: str) -> np.ndarray | None:
        if key not in design:
            issues.append(f'{study_label} requires design_fields["{key}"]')
            return None
        raw_val = design[key]
        if _is_array_descriptor(raw_val):
            if allow_descriptors:
                desc_shape = tuple(raw_val.shape)
                if (len(desc_shape) != 3 or (shape is not None and desc_shape != shape)
                        or np.dtype(raw_val.dtype).kind != 'f'):
                    issues.append(f'{key} descriptor disagrees with float 3D grid')
            else:
                issues.append(f'{key} requires numeric array values, not an unloaded descriptor')
            return None
        arr_val = np.asarray(raw_val)
        if (arr_val.dtype.kind != 'f' or (shape is not None and arr_val.shape != shape)
                or arr_val.ndim != 3 or not np.all(np.isfinite(arr_val) & (arr_val > 0))):
            issues.append(f'{key} must be a finite positive float 3D array matching the grid')
            return None
        return arr_val

    arr_l = _required_3d_field('L_field_m')
    arr_t = _required_3d_field('t_field_m')
    arr_k = _required_3d_field('K_m2')
    arr_cf = _required_3d_field('cF_per_m')
    if study_kind == 'graded_t' and arr_l is not None and ref_l_mm is not None:
        ref_l_m = ref_l_mm * 1e-3
        tol_m = geom_tol_mm * 1e-3 + 4.0 * math.ulp(ref_l_m)
        if float(np.max(np.abs(arr_l - ref_l_m))) > tol_m:
            issues.append('graded_t_study requires uniform sampled L_field_m matching L_cell_m')
    if study_kind == 'graded_l' and arr_t is not None and ref_t_mm is not None:
        ref_t_m = ref_t_mm * 1e-3
        tol_m = geom_tol_mm * 1e-3 + 4.0 * math.ulp(ref_t_m)
        if float(np.max(np.abs(arr_t - ref_t_m))) > tol_m:
            issues.append('graded_l_study requires uniform sampled t_field_m matching t_wall_m')

    # R2-H2 / R3-M1: verify local K_m2 and cF_per_m element-wise against fixed TPMS surrogate.
    expected_cf_bounds: tuple[float, float] | None = None
    if not allow_descriptors and arr_k is not None and arr_l is not None and arr_t is not None:
        if isinstance(tpms_type, str) and tpms_type in allowed_tpms:
            from tm1.cpp_interface import _native_df
            try:
                expected_k, expected_cf = _native_df.fixed(tpms_type, arr_l * 1e3, arr_t * 1e3)
            except ValueError as exc:
                issues.append(f'K_m2 fixed-DF parity failed: {exc}')
            else:
                expected_cf_bounds = (float(np.min(expected_cf)), float(np.max(expected_cf)))
                if not np.all(np.abs(arr_k - expected_k) <= 1e-12 * np.abs(expected_k)):
                    issues.append('design_fields["K_m2"] disagrees with fixed TPMS permeability for sampled L/t')
                if arr_cf is not None and not np.all(np.abs(arr_cf - expected_cf) <= 1e-12 * np.abs(expected_cf)):
                    issues.append('design_fields["cF_per_m"] disagrees with fixed TPMS Forchheimer coefficient for sampled L/t')

    # H3 / R2-H2: enforce scale_K == 1.0, base_K/applied_K pair completeness, and cross-copy/cross-side K parity.
    for label, src in (
        ('df_application.A', side_a), ('df_application.B', side_b),
        ('df_metadata.A', meta_a), ('df_metadata.B', meta_b),
        ('diagnostics.df_metadata.A', diag_a), ('diagnostics.df_metadata.B', diag_b),
        ('effective_settings.flow.sides.A', eff_a), ('effective_settings.flow.sides.B', eff_b),
    ):
        _check_unit_scale_k(src, label, issues, required=False)

    k_field_bounds = (
        (float(np.min(arr_k)), float(np.max(arr_k)))
        if (not allow_descriptors and arr_k is not None)
        else None
    )
    cf_field_bounds = (
        (float(np.min(arr_cf)), float(np.max(arr_cf)))
        if (not allow_descriptors and arr_cf is not None)
        else expected_cf_bounds
    )
    all_k_records: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
    for side_name, app_s, meta_s, diag_s in (('A', side_a, meta_a, diag_a), ('B', side_b, meta_b, diag_b)):
        side_expected_on_result = is_result and is_completed and (side_name in expected_sides)
        side_records = (
            (f'df_application.{side_name}', app_s, layer_b),
            (f'df_metadata.{side_name}', meta_s, layer_b or side_expected_on_result),
            (f'diagnostics.df_metadata.{side_name}', diag_s, layer_b or side_expected_on_result),
        )
        for rec_label, rec, require_pair in side_records:
            if not isinstance(rec, Mapping):
                continue
            has_base = 'base_K' in rec
            has_app = 'applied_K' in rec
            if not (require_pair or has_base or has_app):
                continue
            bk = _parse_bounds_mapping(rec.get('base_K'))
            ak = _parse_bounds_mapping(rec.get('applied_K'))
            if bk is None:
                issues.append(f'{rec_label}.base_K requires a finite {{min, max}} mapping')
            if ak is None:
                issues.append(f'{rec_label}.applied_K requires a finite {{min, max}} mapping')
            if bk is not None and ak is not None:
                if not _bounds_close(ak, bk, rel_tol=1e-12, abs_tol=1e-18):
                    issues.append(f'{rec_label}.applied_K disagrees with base_K')
                if k_field_bounds is not None and not _bounds_close(bk, k_field_bounds, rel_tol=1e-12, abs_tol=1e-18):
                    issues.append(f'{rec_label}.base_K disagrees with design_fields["K_m2"]')
                all_k_records.append((rec_label, bk, ak))
    if len(all_k_records) > 1:
        ref_label, ref_bk, ref_ak = all_k_records[0]
        for rec_label, bk, ak in all_k_records[1:]:
            if not _bounds_close(bk, ref_bk, rel_tol=1e-12, abs_tol=1e-18):
                issues.append(f'{rec_label}.base_K disagrees with {ref_label}')
            if not _bounds_close(ak, ref_ak, rel_tol=1e-12, abs_tol=1e-18):
                issues.append(f'{rec_label}.applied_K disagrees with {ref_label}')

    # R3-M2: verify shared base_cF against loaded cF_per_m (full) and across sides A/B & copies (header/partial + full).
    all_base_cf_records: list[tuple[str, tuple[float, float]]] = []
    for rec_label, rec in (
        ('df_application.A', side_a), ('df_application.B', side_b),
        ('df_metadata.A', meta_a), ('df_metadata.B', meta_b),
        ('diagnostics.df_metadata.A', diag_a), ('diagnostics.df_metadata.B', diag_b),
    ):
        if not isinstance(rec, Mapping) or 'base_cF' not in rec:
            continue
        bcf = _parse_bounds_mapping(rec.get('base_cF'))
        if bcf is None:
            continue
        if cf_field_bounds is not None and not _bounds_close(bcf, cf_field_bounds, rel_tol=1e-12, abs_tol=1e-15):
            issues.append(f'{rec_label}.base_cF disagrees with design_fields["cF_per_m"]')
        all_base_cf_records.append((rec_label, bcf))
    if len(all_base_cf_records) > 1:
        ref_cf_label, ref_bcf = all_base_cf_records[0]
        for rec_label, bcf in all_base_cf_records[1:]:
            if not _bounds_close(bcf, ref_bcf, rel_tol=1e-12, abs_tol=1e-15):
                issues.append(f'{rec_label}.base_cF disagrees with {ref_cf_label}')

    if not layer_b:
        # H2 / R2-M1: mutually exclusive Layer A sub-modes (explicit scalar_sf_const_air vs plain cfd_smooth).
        if variant_entries:
            for label, src in (
                ('df_application.B', side_b),
                ('df_metadata.B', meta_b),
                ('diagnostics.df_metadata.B', diag_b),
                ('effective_settings.flow.sides.A', eff_a),
                ('effective_settings.flow.sides.B', eff_b),
            ):
                if isinstance(src, Mapping) and 'sensitivity_variant' in src:
                    issues.append(f'{label} forbids sensitivity_variant (supported only on side A drag records)')
            for label, var_val in variant_entries:
                if var_val != 'scalar_sf_const_air':
                    issues.append(f'{label}.sensitivity_variant={var_val!r} is unsupported')
            if study_kind != 'graded_l' or params.get('df_mode') != 'cfd_smooth':
                issues.append('sensitivity_variant="scalar_sf_const_air" requires Layer A cfd_smooth graded_l_study')
            if side_a is None or side_b is None:
                issues.append('scalar_sf_const_air requires explicit df_application.A and df_application.B')
            else:
                if side_a.get('sensitivity_variant') != 'scalar_sf_const_air':
                    issues.append('scalar_sf_const_air requires df_application.A.sensitivity_variant="scalar_sf_const_air"')
                if side_a.get('scale_F_mode') not in (None, 'scalar'):
                    issues.append('scalar_sf_const_air df_application.A must use scalar scale_F_mode')
                if side_b.get('scale_F_mode') not in (None, 'scalar'):
                    issues.append('scalar_sf_const_air df_application.B must use scalar scale_F_mode')
                _check_unit_scale_k(side_a, 'df_application.A', issues, required=True)
                _check_unit_scale_k(side_b, 'df_application.B', issues, required=True)
                raw_a_sf = side_a.get('scale_F')
                raw_b_sf = side_b.get('scale_F')
                if not (_is_real_number(raw_a_sf) and float(raw_a_sf) > 0.0):
                    issues.append('scalar_sf_const_air requires finite positive df_application.A.scale_F')
                if not (_is_real_number(raw_b_sf) and math.isclose(float(raw_b_sf), water_gyroid_sf, rel_tol=1e-12, abs_tol=1e-15)):
                    issues.append('scalar_sf_const_air requires df_application.B.scale_F matching hx.sf.water.Gyroid')
                if not allow_descriptors and arr_l is not None and arr_t is not None and _is_real_number(raw_a_sf):
                    widths = _extract_grid_widths(grid, params, shape)
                    if widths is None:
                        issues.append('scalar_sf_const_air requires physical 3D cell widths to verify volume-mean L/t')
                    else:
                        dx, dy, dz = widths
                        vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
                        total_vol = float(np.sum(vol))
                        l_vol_mean = float(np.sum(arr_l * 1e3 * vol) / total_vol)
                        t_vol_mean = float(np.sum(arr_t * 1e3 * vol) / total_vol)
                        from tm1.cpp_interface import _native_df
                        try:
                            expected_air_sf = float(_native_df.gyroid_air_hx_sf(l_vol_mean, t_vol_mean))
                        except ValueError as exc:
                            issues.append(f'scalar_sf_const_air gyroid_air_hx_sf failed: {exc}')
                        else:
                            if not math.isclose(float(raw_a_sf), expected_air_sf, rel_tol=1e-12, abs_tol=1e-15):
                                issues.append(
                                    'scalar_sf_const_air df_application.A.scale_F disagrees with '
                                    'gyroid_air_hx_sf(L_vol_mean, t_vol_mean)'
                                )
                if isinstance(eff_study, Mapping) and eff_study.get('sensitivity_variant') != 'scalar_sf_const_air':
                    issues.append('effective_settings.study_execution.sensitivity_variant disagrees with df_application.A')
                for side_name, m_src, d_src, e_src, expected_sf, expect_var in (
                    ('A', meta_a, diag_a, eff_a, raw_a_sf, True),
                    ('B', meta_b, diag_b, eff_b, water_gyroid_sf, False),
                ):
                    for label, src, is_meta_copy in (
                        (f'df_metadata.{side_name}', m_src, True),
                        (f'diagnostics.df_metadata.{side_name}', d_src, True),
                        (f'effective_settings.flow.sides.{side_name}', e_src, False),
                    ):
                        if not isinstance(src, Mapping):
                            continue
                        if not is_meta_copy and side_name not in expected_sides and src.get('solved') is False:
                            continue
                        _check_unit_scale_k(src, label, issues, required=True)
                        if src.get('scale_F_mode') not in (None, 'scalar'):
                            issues.append(f'{label} must use scalar scale_F_mode')
                        if is_meta_copy and expect_var and src.get('sensitivity_variant') != 'scalar_sf_const_air':
                            issues.append(f'{label}.sensitivity_variant must be "scalar_sf_const_air"')
                        sf_val = src.get('scale_F')
                        if _is_real_number(expected_sf):
                            if not (_is_real_number(sf_val) and math.isclose(float(sf_val), float(expected_sf), rel_tol=1e-12, abs_tol=1e-15)):
                                issues.append(f'{label}.scale_F disagrees with scalar_sf_const_air')
                        if is_meta_copy:
                            b_cf = _parse_bounds_mapping(src.get('base_cF'))
                            a_cf = _parse_bounds_mapping(src.get('applied_cF'))
                            if b_cf is None:
                                issues.append(f'{label}.base_cF requires a finite {{min, max}} mapping')
                            if a_cf is None:
                                issues.append(f'{label}.applied_cF requires a finite {{min, max}} mapping')
                            if b_cf is not None and a_cf is not None and _is_real_number(sf_val):
                                if not _bounds_close(a_cf, (b_cf[0] * float(sf_val), b_cf[1] * float(sf_val))):
                                    issues.append(f'{label}.applied_cF disagrees with scale_F * base_cF')
                    if isinstance(m_src, Mapping) and isinstance(d_src, Mapping):
                        for cf_key in ('base_cF', 'applied_cF'):
                            mb = _parse_bounds_mapping(m_src.get(cf_key))
                            db = _parse_bounds_mapping(d_src.get(cf_key))
                            if mb is not None and db is not None and not _bounds_close(mb, db):
                                issues.append(f'diagnostics.df_metadata.{side_name}.{cf_key} disagrees with df_metadata.{side_name}')
        else:
            # Plain Layer A cfd_smooth: require unit scale_K and scale_F across all records and execution settings.
            for side_name, a_src, m_src, d_src, e_src in (
                ('A', side_a, meta_a, diag_a, eff_a),
                ('B', side_b, meta_b, diag_b, eff_b),
            ):
                cf_records: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
                for label, src, is_meta_copy in (
                    (f'df_application.{side_name}', a_src, False),
                    (f'df_metadata.{side_name}', m_src, True),
                    (f'diagnostics.df_metadata.{side_name}', d_src, True),
                    (f'effective_settings.flow.sides.{side_name}', e_src, False),
                ):
                    if not isinstance(src, Mapping):
                        continue
                    if (label.startswith('effective_settings.')
                            and side_name not in expected_sides and src.get('solved') is False):
                        continue
                    if src.get('scale_F_mode') not in (None, 'scalar'):
                        issues.append(f'{label} must use scalar scale_F_mode in plain cfd_smooth study mode')
                    _check_unit_scale_k(src, label, issues, required=True)
                    _check_unit_scale_f(src, label, issues, required=True)
                    if is_meta_copy or ('base_cF' in src) or ('applied_cF' in src):
                        b_cf = _parse_bounds_mapping(src.get('base_cF'))
                        a_cf = _parse_bounds_mapping(src.get('applied_cF'))
                        if b_cf is None:
                            issues.append(f'{label}.base_cF requires a finite {{min, max}} mapping')
                        if a_cf is None:
                            issues.append(f'{label}.applied_cF requires a finite {{min, max}} mapping')
                        if b_cf is not None and a_cf is not None:
                            if not _bounds_close(a_cf, b_cf):
                                issues.append(f'{label}.applied_cF disagrees with base_cF in plain cfd_smooth study mode')
                            cf_records.append((label, b_cf, a_cf))
                if len(cf_records) > 1:
                    ref_l, ref_b, ref_a = cf_records[0]
                    for rec_l, rb, ra in cf_records[1:]:
                        if not _bounds_close(rb, ref_b):
                            issues.append(f'{rec_l}.base_cF disagrees with {ref_l}')
                        if not _bounds_close(ra, ref_a):
                            issues.append(f'{rec_l}.applied_cF disagrees with {ref_l}')
        return study_kind, True, False, issues

    # Layer B: explicit per-cell Rule C invariants (H1-H3, M1-M5, R2-H1..R2-M2).
    for label, _ in variant_entries:
        issues.append(f'{label} forbids sensitivity_variant in per_cell_hx_transfer mode')
    if raw_per_cell is not True:
        issues.append('per-cell Rule C evidence requires parameters.per_cell_hx_transfer=True')
    if (params.get('df_mode') != 'experimental' or params.get('tpms_type') != 'Gyroid'
            or params.get('fluid_type_A') != 'air' or params.get('fluid_type_B') != 'water'):
        issues.append('forchheimer_scale_A requires 3D continuous Gyroid air/water experimental parameters')
    if strict_case and params.get('fluid_B_cfg') is None:
        issues.append('per_cell_hx_transfer requires active water side B')

    # M4: strict bool geometry_extrapolation, cross-copy & cross-side consistency, and HX reference_geometry_mm.
    expected_geom_app = _EXPECTED_GEOM_APP[study_kind]
    observed_extrap: list[tuple[str, bool]] = []
    for label, src, side_is_a in (
        ('df_application.A', side_a, True),
        ('df_metadata.A', meta_a, True),
        ('diagnostics.df_metadata.A', diag_a, True),
        ('df_application.B', side_b, False),
        ('df_metadata.B', meta_b, False),
        ('diagnostics.df_metadata.B', diag_b, False),
    ):
        if not isinstance(src, Mapping):
            continue
        if 'geometry_extrapolation' in src and type(src['geometry_extrapolation']) is not bool:
            issues.append(f'{label}.geometry_extrapolation must be boolean')
            continue
        g_extrap = src.get('geometry_extrapolation', False)
        observed_extrap.append((label, g_extrap))
        g_app = src.get('geometry_application')
        target_app = expected_geom_app if side_is_a else 'water-geometry-transfer'
        if g_extrap is True:
            if g_app != target_app:
                issues.append(f'{label}.geometry_application must be {target_app!r} when geometry_extrapolation=True')
        elif g_app:
            issues.append(f'{label}.geometry_application must be absent when geometry_extrapolation is not True')
        if g_extrap is True or 'reference_geometry_mm' in src:
            ref_geom = src.get('reference_geometry_mm')
            if (not isinstance(ref_geom, Mapping) or set(ref_geom) != {'L', 't'}
                    or not (_is_real_number(ref_geom.get('L')) and _is_real_number(ref_geom.get('t')))
                    or abs(float(ref_geom['L']) - hx_l_mm) > geom_tol_mm
                    or abs(float(ref_geom['t']) - hx_t_mm) > geom_tol_mm):
                issues.append(f'{label}.reference_geometry_mm must match hx.geometry_mm ({hx_l_mm}, {hx_t_mm})')
    if len({val for _, val in observed_extrap}) > 1:
        issues.append('geometry_extrapolation declarations disagree across df_application, df_metadata, and sides A/B')

    sf_arr: np.ndarray | None = None
    if side_a is None or side_a.get('scale_F_mode') != 'field':
        issues.append('per-cell Rule C requires df_application.A.scale_F_mode="field"')
    else:
        _check_hx_source_mapping(side_a, air_campaign, 'df_application.A', issues)
        _check_unit_scale_k(side_a, 'df_application.A', issues, required=True)
        if side_a.get('scale_F') is not None:
            issues.append('field scale_F_mode forbids scalar scale_F')
        rec_min, rec_max = side_a.get('scale_F_min'), side_a.get('scale_F_max')
        if not (_is_real_number(rec_min) and float(rec_min) > 0 and _is_real_number(rec_max) and float(rec_max) >= float(rec_min)):
            issues.append('field scale_F_mode requires finite positive scale_F_min <= scale_F_max')
        rec_sha = side_a.get('scale_F_sha256')
        if not isinstance(rec_sha, str) or len(rec_sha) != 64 or any(c not in '0123456789abcdef' for c in rec_sha):
            issues.append('field scale_F_mode requires a 64-char hex scale_F_sha256')
        side_a_base_cf = _parse_bounds_mapping(side_a.get('base_cF'))
        side_a_app_cf = _parse_bounds_mapping(side_a.get('applied_cF'))
        if side_a_base_cf is None:
            issues.append('df_application.A.base_cF requires a finite {min, max} mapping')
        if side_a_app_cf is None:
            issues.append('df_application.A.applied_cF requires a finite {min, max} mapping')
        for copy_label, copy_a in (('df_metadata.A', meta_a), ('diagnostics.df_metadata.A', diag_a)):
            if copy_a is None:
                continue
            _check_hx_source_mapping(copy_a, air_campaign, copy_label, issues)
            _check_unit_scale_k(copy_a, copy_label, issues, required=True)
            if copy_a.get('scale_F_mode') != 'field' or copy_a.get('scale_F') is not None:
                issues.append(f'{copy_label} must use field scale_F_mode without scalar scale_F')
            for key in ('scale_F_min', 'scale_F_max'):
                mv, rv = copy_a.get(key), side_a.get(key)
                if not (_is_real_number(mv) and _is_real_number(rv)
                        and math.isclose(float(mv), float(rv), rel_tol=1e-12, abs_tol=1e-15)):
                    issues.append(f'{copy_label}.{key} disagrees with df_application.A')
            if copy_a.get('scale_F_sha256') != rec_sha:
                issues.append(f'{copy_label}.scale_F_sha256 disagrees with df_application.A')
            copy_base_cf = _parse_bounds_mapping(copy_a.get('base_cF'))
            copy_app_cf = _parse_bounds_mapping(copy_a.get('applied_cF'))
            if copy_base_cf is None:
                issues.append(f'{copy_label}.base_cF requires a finite {{min, max}} mapping')
            elif side_a_base_cf is not None and not _bounds_close(copy_base_cf, side_a_base_cf):
                issues.append(f'{copy_label}.base_cF disagrees with df_application.A')
            if copy_app_cf is None:
                issues.append(f'{copy_label}.applied_cF requires a finite {{min, max}} mapping')
            elif side_a_app_cf is not None and not _bounds_close(copy_app_cf, side_a_app_cf):
                issues.append(f'{copy_label}.applied_cF disagrees with df_application.A')
        if 'forchheimer_scale_A' not in design:
            issues.append('per-cell Rule C requires design_fields["forchheimer_scale_A"]')
        else:
            raw_field = design['forchheimer_scale_A']
            if allow_descriptors and _is_array_descriptor(raw_field):
                if (shape is not None and tuple(raw_field.shape) != shape) or np.dtype(raw_field.dtype).kind != 'f':
                    issues.append('forchheimer_scale_A descriptor disagrees with float 3D grid')
            elif _is_array_descriptor(raw_field):
                issues.append('forchheimer_scale_A requires numeric array values, not an unloaded descriptor')
            else:
                arr = np.asarray(raw_field)
                if (arr.dtype.kind != 'f' or (shape is not None and arr.shape != shape)
                        or arr.ndim != 3 or not np.all(np.isfinite(arr) & (arr > 0))):
                    issues.append('forchheimer_scale_A must be a finite positive float 3D array matching the grid')
                else:
                    sf_arr = arr
                    if _is_real_number(rec_min) and not math.isclose(float(rec_min), float(np.min(arr)), rel_tol=1e-12, abs_tol=1e-15):
                        issues.append('df_application.A.scale_F_min disagrees with forchheimer_scale_A')
                    if _is_real_number(rec_max) and not math.isclose(float(rec_max), float(np.max(arr)), rel_tol=1e-12, abs_tol=1e-15):
                        issues.append('df_application.A.scale_F_max disagrees with forchheimer_scale_A')
                    if isinstance(rec_sha, str) and rec_sha != forchheimer_scale_digest(arr):
                        issues.append('df_application.A.scale_F_sha256 disagrees with forchheimer_scale_A')
        if eff_a is not None:
            if eff_a.get('solved') is not True:
                issues.append('effective_settings.flow.sides.A must be solved')
            _check_unit_scale_k(eff_a, 'effective_settings.flow.sides.A', issues, required=True)
            if eff_a.get('scale_F_mode') != 'field' or eff_a.get('scale_F') is not None:
                issues.append('effective_settings.flow.sides.A must use field mode without scalar scale_F')
            for key in ('scale_F_min', 'scale_F_max'):
                ev, rv = eff_a.get(key), side_a.get(key)
                if not (_is_real_number(ev) and _is_real_number(rv)
                        and math.isclose(float(ev), float(rv), rel_tol=1e-12, abs_tol=1e-15)):
                    issues.append(f'effective_settings.flow.sides.A.{key} disagrees with df_application.A')

    if not allow_descriptors and arr_l is not None and arr_t is not None:
        l_mm_arr = arr_l * 1e3
        t_mm_arr = arr_t * 1e3
        at_shanghai = bool(
            np.all(np.abs(l_mm_arr - hx_l_mm) <= geom_tol_mm)
            and np.all(np.abs(t_mm_arr - hx_t_mm) <= geom_tol_mm)
        )
        expected_extrap = not at_shanghai
        for label, src in (
            ('df_application.A', side_a),
            ('df_metadata.A', meta_a),
            ('diagnostics.df_metadata.A', diag_a),
            ('df_application.B', side_b),
            ('df_metadata.B', meta_b),
            ('diagnostics.df_metadata.B', diag_b),
        ):
            if isinstance(src, Mapping) and type(src.get('geometry_extrapolation', False)) is bool:
                if src.get('geometry_extrapolation', False) is not expected_extrap:
                    issues.append(f'{label}.geometry_extrapolation disagrees with sampled L/t fields')
        if sf_arr is not None and (study_kind != 'graded_t' or not strict_case):
            from tm1.cpp_interface import _native_df
            try:
                expected_sf = _native_df.gyroid_air_hx_sf(l_mm_arr, t_mm_arr)
            except ValueError as exc:
                issues.append(f'forchheimer_scale_A Rule C parity failed: {exc}')
            else:
                if not np.all(np.abs(sf_arr - expected_sf) <= 1e-12 * np.abs(expected_sf)):
                    issues.append('forchheimer_scale_A disagrees with per-cell Rule C gyroid_air_hx_sf(L, t)')

    # M5: strict {min, max} base_cF/applied_cF, multiplication check, and diagnostics.df_metadata parity on side B.
    side_b_base_cf: tuple[float, float] | None = None
    side_b_app_cf: tuple[float, float] | None = None
    if side_b is None:
        issues.append('per_cell_hx_transfer requires explicit df_application.B water calibration record')
    else:
        _check_hx_source_mapping(side_b, water_campaign, 'df_application.B', issues)
        _check_unit_scale_k(side_b, 'df_application.B', issues, required=True)
        raw_b_sf = side_b.get('scale_F') if 'scale_F' in side_b else None
        if not (_is_real_number(raw_b_sf) and math.isclose(float(raw_b_sf), water_gyroid_sf, rel_tol=1e-12, abs_tol=1e-15)):
            issues.append('df_application.B.scale_F must match calibrated hx.sf.water.Gyroid')
        side_b_base_cf = _parse_bounds_mapping(side_b.get('base_cF'))
        side_b_app_cf = _parse_bounds_mapping(side_b.get('applied_cF'), allow_unordered=True)
        if side_b_base_cf is None:
            issues.append('df_application.B.base_cF requires a finite {min, max} mapping')
        if side_b_app_cf is None:
            issues.append('df_application.B.applied_cF requires a finite {min, max} mapping')
        else:
            if side_b_base_cf is not None and _is_real_number(raw_b_sf):
                for idx, key in ((0, 'min'), (1, 'max')):
                    if not math.isclose(side_b_app_cf[idx], side_b_base_cf[idx] * float(raw_b_sf), rel_tol=1e-12, abs_tol=1e-15):
                        issues.append(f'df_application.B.applied_cF.{key} disagrees with scale_F * base_cF')
            if side_b_app_cf[0] > side_b_app_cf[1]:
                issues.append('df_application.B.applied_cF requires finite min <= max')
    for copy_label, copy_b in (('df_metadata.B', meta_b), ('diagnostics.df_metadata.B', diag_b)):
        if copy_b is None:
            continue
        _check_hx_source_mapping(copy_b, water_campaign, copy_label, issues)
        _check_unit_scale_k(copy_b, copy_label, issues, required=True)
        if copy_b.get('scale_F_mode') not in (None, 'scalar'):
            issues.append(f'{copy_label} must use scalar scale_F_mode')
        raw_copy_b_sf = copy_b.get('scale_F') if 'scale_F' in copy_b else None
        if not (_is_real_number(raw_copy_b_sf) and math.isclose(float(raw_copy_b_sf), water_gyroid_sf, rel_tol=1e-12, abs_tol=1e-15)):
            issues.append(f'{copy_label}.scale_F must match calibrated hx.sf.water.Gyroid')
        copy_base_cf = _parse_bounds_mapping(copy_b.get('base_cF'))
        copy_app_cf = _parse_bounds_mapping(copy_b.get('applied_cF'))
        if copy_base_cf is None:
            issues.append(f'{copy_label}.base_cF requires a finite {{min, max}} mapping')
        elif side_b_base_cf is not None and not _bounds_close(copy_base_cf, side_b_base_cf):
            issues.append(f'{copy_label}.base_cF disagrees with df_application.B')
        if copy_app_cf is None:
            issues.append(f'{copy_label}.applied_cF requires a finite {{min, max}} mapping')
        else:
            if copy_base_cf is not None and _is_real_number(raw_copy_b_sf):
                for idx, key in ((0, 'min'), (1, 'max')):
                    if not math.isclose(copy_app_cf[idx], copy_base_cf[idx] * float(raw_copy_b_sf), rel_tol=1e-12, abs_tol=1e-15):
                        issues.append(f'{copy_label}.applied_cF.{key} disagrees with scale_F * base_cF')
            if side_b_app_cf is not None:
                for idx, key in ((0, 'min'), (1, 'max')):
                    if not math.isclose(copy_app_cf[idx], side_b_app_cf[idx], rel_tol=1e-12, abs_tol=1e-15):
                        issues.append(f'{copy_label}.applied_cF.{key} disagrees with df_application.B')
    if eff_b is not None:
        if eff_b.get('solved') is not True or eff_b.get('scale_F_mode') not in (None, 'scalar'):
            issues.append('effective_settings.flow.sides.B must be solved in scalar mode')
        _check_unit_scale_k(eff_b, 'effective_settings.flow.sides.B', issues, required=True)
        ev_b = eff_b.get('scale_F')
        if not (_is_real_number(ev_b) and math.isclose(float(ev_b), water_gyroid_sf, rel_tol=1e-12, abs_tol=1e-15)):
            issues.append('effective_settings.flow.sides.B.scale_F must match calibrated hx.sf.water.Gyroid')

    return study_kind, True, True, issues


def audit_rule_c_provenance(
    params,
    design,
    shape,
    *,
    grid_dimension,
    df_meta=_MISSING,
    diag_df_meta=_MISSING,
    effective_settings=_MISSING,
    execution_record=_MISSING,
    input_resolution=_MISSING,
    config_snapshot=None,
    grid=None,
    allow_descriptors: bool = False,
    strict_case: bool = False,
    is_result: bool = False,
    is_completed: bool = True,
) -> tuple[bool, bool, list[str]]:
    """Audit Layer A (graded study) and Layer B (per-cell Rule C) provenance invariants."""
    _, layer_a, layer_b, issues = _audit_study_rule_c_core(
        params,
        design,
        shape,
        grid_dimension=grid_dimension,
        df_meta=df_meta,
        diag_df_meta=diag_df_meta,
        effective_settings=effective_settings,
        execution_record=execution_record,
        input_resolution=input_resolution,
        config_snapshot=config_snapshot,
        grid=grid,
        allow_descriptors=allow_descriptors,
        strict_case=strict_case,
        is_result=is_result,
        is_completed=is_completed,
    )
    return layer_a, layer_b, issues


def validate_forchheimer_scale_field(case, shape):
    """Enforce bidirectional consistency for graded study and per-cell side A Rule C fields."""
    _, _, issues = audit_rule_c_provenance(
        getattr(case, 'parameters', None),
        getattr(case, 'design_fields', None),
        shape,
        grid_dimension=getattr(case, 'grid', {}).get('dimension'),
        config_snapshot=getattr(case, 'config_snapshot', None),
        grid=getattr(case, 'grid', None),
        strict_case=True,
        is_result=False,
    )
    if issues:
        raise ValueError(issues[0])


def audit_study_rule_c(metadata, grid=None) -> tuple[str | None, bool, bool, list[str]]:
    """Audit Layer A/B graded study and Rule C provenance on result metadata."""
    meta = metadata if isinstance(metadata, Mapping) else {}
    params = meta.get('parameters') if isinstance(meta.get('parameters'), Mapping) else {}
    raw_diag = meta.get('diagnostics', _MISSING)
    diag = raw_diag if isinstance(raw_diag, Mapping) else None
    shape = None
    dim = grid.get('dimension') if isinstance(grid, Mapping) else meta.get('dimension')
    if isinstance(grid, Mapping):
        axes = grid.get('axis_order')
        if isinstance(axes, (list, tuple)) and all(('d' + str(a)) in grid for a in axes):
            shape = tuple(len(grid['d' + str(a)]) for a in axes)
    if shape is None and all(_is_real_number(params.get(k)) for k in ('Nx', 'Ny', 'Nz')):
        shape = (int(params['Nx']), int(params['Ny']), int(params['Nz']))
    return _audit_study_rule_c_core(
        params,
        meta.get('design_fields'),
        shape,
        grid_dimension=dim,
        df_meta=meta.get('df_metadata', _MISSING),
        diag_df_meta=diag.get('df_metadata', _MISSING) if diag is not None else _MISSING,
        effective_settings=meta.get('effective_settings', _MISSING),
        execution_record=meta.get('execution_record', _MISSING),
        input_resolution=meta.get('input_resolution', _MISSING),
        grid=grid,
        is_result=True,
        is_completed=True,
    )


def audit_result_rule_c(metadata, grid=None) -> tuple[bool, bool, list[str]]:
    """Audit Layer A/B graded study and Rule C provenance on result metadata."""
    _, layer_a, layer_b, issues = audit_study_rule_c(metadata, grid)
    return layer_a, layer_b, issues


def validate_case(case):
    shape = validate_grid(case.grid)
    validate_case_air_pressures(case)
    if "thermal_geometry" in case.parameters:
        validate_thermal_geometry(case.parameters["thermal_geometry"], shape)
    for key, value in case.design_fields.items():
        if isinstance(value, np.ndarray) and value.ndim and value.shape != shape:
            raise ValueError(f'design field {key} shape disagrees with grid')
    validate_forchheimer_scale_field(case, shape)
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
    raw_diag = meta.get('diagnostics', _MISSING)
    diag = raw_diag if isinstance(raw_diag, Mapping) else None
    _, _, issues = audit_rule_c_provenance(
        meta.get('parameters'),
        meta.get('design_fields'),
        shape,
        grid_dimension=result.grid.get('dimension'),
        df_meta=meta.get('df_metadata', _MISSING),
        diag_df_meta=diag.get('df_metadata', _MISSING) if diag is not None else _MISSING,
        effective_settings=meta.get('effective_settings', _MISSING),
        execution_record=meta.get('execution_record', _MISSING),
        input_resolution=meta.get('input_resolution', _MISSING),
        grid=result.grid,
        allow_descriptors=allow_descriptors,
        is_result=True,
        is_completed=(execution == 'completed'),
    )
    if issues:
        raise ValueError(issues[0])
    return result
