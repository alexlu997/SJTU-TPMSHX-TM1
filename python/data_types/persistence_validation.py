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


def _audit_study_rule_c_core(
    params,
    design,
    shape,
    *,
    grid_dimension,
    df_meta=None,
    effective_settings=None,
    allow_descriptors: bool = False,
    strict_case: bool = False,
) -> tuple[str | None, bool, bool, list[str]]:
    """Audit Layer A (graded study) and Layer B (per-cell Rule C) provenance invariants."""
    params = params if isinstance(params, Mapping) else {}
    design = design if isinstance(design, Mapping) else {}
    df_app = params.get('df_application') if isinstance(params.get('df_application'), Mapping) else {}
    df_meta = df_meta if isinstance(df_meta, Mapping) else {}
    eff_flow = effective_settings.get('flow') if isinstance(effective_settings, Mapping) else None
    eff_sides = eff_flow.get('sides') if isinstance(eff_flow, Mapping) else None
    eff_sides = eff_sides if isinstance(eff_sides, Mapping) else {}
    issues: list[str] = []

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

    for side in ('A', 'B'):
        for src in (df_app.get(side), df_meta.get(side), eff_sides.get(side)):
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
    meta_a = df_meta.get('A') if isinstance(df_meta.get('A'), Mapping) else None
    meta_b = df_meta.get('B') if isinstance(df_meta.get('B'), Mapping) else None
    eff_a = eff_sides.get('A') if isinstance(eff_sides.get('A'), Mapping) else None
    eff_b = eff_sides.get('B') if isinstance(eff_sides.get('B'), Mapping) else None

    layer_b = (
        ('per_cell_hx_transfer' in params and raw_per_cell is not False)
        or 'forchheimer_scale_A' in design
        or bool(extra_scale_keys)
        or any(
            isinstance(src, Mapping) and src.get('scale_F_mode') == 'field'
            for src in (side_a, side_b, meta_a, meta_b, eff_a, eff_b)
        )
        or any(
            isinstance(src, Mapping) and src.get('geometry_application') in _RULE_C_GEOM_APPS
            for src in (side_a, meta_a)
        )
    )
    layer_a = (
        ('graded_t_study' in params and raw_graded_t is not False)
        or ('graded_l_study' in params and raw_graded_l is not False)
        or ('graded_lt_sensitivity_study' in params and raw_graded_lt is not False)
        or ('study_reference_geometry_mm' in params)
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
        inferred = next(
            (
                _RULE_C_GEOM_APPS[src['geometry_application']]
                for src in (side_a, meta_a)
                if isinstance(src, Mapping) and src.get('geometry_application') in _RULE_C_GEOM_APPS
            ),
            None,
        )
        study_kind = inferred or 'graded_t'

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

    from tm1.data_types.compute_config import (
        graded_l_mean_cell_mm,
        graded_t_mean_wall_mm,
        validate_uniform_graded_l_mm,
        validate_uniform_graded_t_mm,
    )

    cf = params.get('continuous_field')
    l_cell_m = params.get('L_cell_m')
    t_wall_m = params.get('t_wall_m')
    ref_l_expected: float | None = None
    ref_t_expected: float | None = None

    if study_kind == 'graded_t':
        if not _is_real_number(l_cell_m):
            issues.append('graded_t_study requires finite L_cell_m')
        else:
            ref_l_expected = float(l_cell_m) * 1e3
            l_err = validate_uniform_graded_l_mm(cf, ref_l_expected, geom_tol_mm)
            if l_err is not None:
                issues.append(l_err)
        mean_t_mm = graded_t_mean_wall_mm(cf)
        ref_t_expected = mean_t_mm
        if mean_t_mm is None or not _is_real_number(t_wall_m) or abs(float(t_wall_m) * 1e3 - mean_t_mm) > geom_tol_mm:
            issues.append('graded_t_study requires t_wall_m matching mean(t_ctrl)')
    elif study_kind == 'graded_l':
        if not _is_real_number(t_wall_m):
            issues.append('graded_l_study requires finite t_wall_m')
        else:
            ref_t_expected = float(t_wall_m) * 1e3
            t_err = validate_uniform_graded_t_mm(cf, ref_t_expected, geom_tol_mm)
            if t_err is not None:
                issues.append(t_err)
        mean_l_mm = graded_l_mean_cell_mm(cf)
        ref_l_expected = mean_l_mm
        if mean_l_mm is None or not _is_real_number(l_cell_m) or abs(float(l_cell_m) * 1e3 - mean_l_mm) > geom_tol_mm:
            issues.append('graded_l_study requires L_cell_m matching mean(L_ctrl)')
        if not layer_b and params.get('df_mode') == 'experimental':
            issues.append('graded_l_study with df_mode="experimental" requires per_cell_hx_transfer=True')
    else:
        mean_l_mm = graded_l_mean_cell_mm(cf)
        mean_t_mm = graded_t_mean_wall_mm(cf)
        ref_l_expected = mean_l_mm
        ref_t_expected = mean_t_mm
        if mean_l_mm is None or not _is_real_number(l_cell_m) or abs(float(l_cell_m) * 1e3 - mean_l_mm) > geom_tol_mm:
            issues.append('graded_lt_sensitivity_study requires L_cell_m matching mean(L_ctrl)')
        if mean_t_mm is None or not _is_real_number(t_wall_m) or abs(float(t_wall_m) * 1e3 - mean_t_mm) > geom_tol_mm:
            issues.append('graded_lt_sensitivity_study requires t_wall_m matching mean(t_ctrl)')
        if not layer_b:
            issues.append('graded_lt_sensitivity_study requires per_cell_hx_transfer=True')

    if 'study_reference_geometry_mm' in params:
        ref = params['study_reference_geometry_mm']
        if (not isinstance(ref, (list, tuple)) or len(ref) != 2
                or not all(_is_real_number(v) for v in ref)
                or ref_l_expected is None or ref_t_expected is None
                or abs(float(ref[0]) - ref_l_expected) > geom_tol_mm
                or abs(float(ref[1]) - ref_t_expected) > geom_tol_mm):
            issues.append('study_reference_geometry_mm disagrees with study reference [L_mm, t_mm]')

    def _loaded_3d_field(key: str) -> np.ndarray | None:
        if key not in design:
            return None
        raw_val = design[key]
        if _is_array_descriptor(raw_val):
            if allow_descriptors:
                if (shape is not None and tuple(raw_val.shape) != shape) or np.dtype(raw_val.dtype).kind != 'f':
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

    arr_l = _loaded_3d_field('L_field_m')
    arr_t = _loaded_3d_field('t_field_m')
    if study_kind == 'graded_t' and arr_l is not None and _is_real_number(l_cell_m):
        if float(np.max(np.abs(arr_l * 1e3 - float(l_cell_m) * 1e3))) > geom_tol_mm:
            issues.append('graded_t_study requires uniform sampled L_field_m matching L_cell_m')
    if study_kind == 'graded_l' and arr_t is not None and _is_real_number(t_wall_m):
        if float(np.max(np.abs(arr_t * 1e3 - float(t_wall_m) * 1e3))) > geom_tol_mm:
            issues.append('graded_l_study requires uniform sampled t_field_m matching t_wall_m')

    if not layer_b:
        return study_kind, True, False, issues

    # Layer B: explicit per-cell Rule C invariants (H1 + H2 + R2-M1 + PR L0 decoupled 7/0.6 & parity).
    if raw_per_cell is not True:
        issues.append('per-cell Rule C evidence requires parameters.per_cell_hx_transfer=True')
    if (params.get('df_mode') != 'experimental' or params.get('tpms_type') != 'Gyroid'
            or params.get('fluid_type_A') != 'air' or params.get('fluid_type_B') != 'water'):
        issues.append('forchheimer_scale_A requires 3D continuous Gyroid air/water experimental parameters')
    if strict_case and params.get('fluid_B_cfg') is None:
        issues.append('per_cell_hx_transfer requires active water side B')

    expected_geom_app = _EXPECTED_GEOM_APP[study_kind]
    for label, src in (('df_application.A', side_a), ('df_metadata.A', meta_a)):
        if not isinstance(src, Mapping):
            continue
        g_extrap = src.get('geometry_extrapolation')
        g_app = src.get('geometry_application')
        if g_extrap is True:
            if g_app != expected_geom_app:
                issues.append(
                    f'{label}.geometry_application must be {expected_geom_app!r} when geometry_extrapolation=True'
                )
        elif g_app:
            issues.append(f'{label}.geometry_application must be absent when geometry_extrapolation is not True')
    for label, src in (('df_application.B', side_b), ('df_metadata.B', meta_b)):
        if not isinstance(src, Mapping):
            continue
        g_extrap = src.get('geometry_extrapolation')
        g_app = src.get('geometry_application')
        if g_extrap is True:
            if g_app != 'water-geometry-transfer':
                issues.append(
                    f'{label}.geometry_application must be "water-geometry-transfer" when geometry_extrapolation=True'
                )
        elif g_app:
            issues.append(f'{label}.geometry_application must be absent when geometry_extrapolation is not True')

    sf_arr: np.ndarray | None = None
    if side_a is None or side_a.get('scale_F_mode') != 'field':
        issues.append('per-cell Rule C requires df_application.A.scale_F_mode="field"')
    else:
        _check_hx_source_mapping(side_a, air_campaign, 'df_application.A', issues)
        if side_a.get('scale_F') is not None:
            issues.append('field scale_F_mode forbids scalar scale_F')
        rec_min, rec_max = side_a.get('scale_F_min'), side_a.get('scale_F_max')
        if not (_is_real_number(rec_min) and float(rec_min) > 0 and _is_real_number(rec_max) and float(rec_max) >= float(rec_min)):
            issues.append('field scale_F_mode requires finite positive scale_F_min <= scale_F_max')
        rec_sha = side_a.get('scale_F_sha256')
        if not isinstance(rec_sha, str) or len(rec_sha) != 64 or any(c not in '0123456789abcdef' for c in rec_sha):
            issues.append('field scale_F_mode requires a 64-char hex scale_F_sha256')
        if meta_a is not None:
            _check_hx_source_mapping(meta_a, air_campaign, 'df_metadata.A', issues)
            if meta_a.get('scale_F_mode') != 'field' or meta_a.get('scale_F') is not None:
                issues.append('df_metadata.A must use field scale_F_mode without scalar scale_F')
            for key in ('scale_F_min', 'scale_F_max'):
                mv, rv = meta_a.get(key), side_a.get(key)
                if not (_is_real_number(mv) and _is_real_number(rv)
                        and math.isclose(float(mv), float(rv), rel_tol=1e-12, abs_tol=1e-15)):
                    issues.append(f'df_metadata.A.{key} disagrees with df_application.A')
            if meta_a.get('scale_F_sha256') != rec_sha:
                issues.append('df_metadata.A.scale_F_sha256 disagrees with df_application.A')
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
            if eff_a.get('scale_F_mode') != 'field' or eff_a.get('scale_F') is not None:
                issues.append('effective_settings.flow.sides.A must use field mode without scalar scale_F')
            for key in ('scale_F_min', 'scale_F_max'):
                ev, rv = eff_a.get(key), side_a.get(key)
                if not (_is_real_number(ev) and _is_real_number(rv)
                        and math.isclose(float(ev), float(rv), rel_tol=1e-12, abs_tol=1e-15)):
                    issues.append(f'effective_settings.flow.sides.A.{key} disagrees with df_application.A')

    if not allow_descriptors and (arr_l is None or arr_t is None):
        if 'L_field_m' not in design or 't_field_m' not in design:
            issues.append('per-cell Rule C requires design_fields["L_field_m"] and design_fields["t_field_m"]')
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
            ('df_application.B', side_b),
            ('df_metadata.B', meta_b),
        ):
            if isinstance(src, Mapping) and bool(src.get('geometry_extrapolation', False)) != expected_extrap:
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

    if side_b is None:
        issues.append('per_cell_hx_transfer requires explicit df_application.B water calibration record')
    else:
        _check_hx_source_mapping(side_b, water_campaign, 'df_application.B', issues)
        raw_b_sf = side_b.get('scale_F') if 'scale_F' in side_b else None
        if not (_is_real_number(raw_b_sf) and math.isclose(float(raw_b_sf), water_gyroid_sf, rel_tol=1e-12, abs_tol=1e-15)):
            issues.append('df_application.B.scale_F must match calibrated hx.sf.water.Gyroid')
        base_cf, app_cf = side_b.get('base_cF'), side_b.get('applied_cF')
        if isinstance(base_cf, Mapping) and isinstance(app_cf, Mapping) and _is_real_number(raw_b_sf):
            for key in ('min', 'max'):
                bv, av = base_cf.get(key), app_cf.get(key)
                if _is_real_number(bv) and _is_real_number(av):
                    if not math.isclose(float(av), float(bv) * float(raw_b_sf), rel_tol=1e-12, abs_tol=1e-15):
                        issues.append(f'df_application.B.applied_cF.{key} disagrees with scale_F * base_cF')
    if meta_b is not None:
        _check_hx_source_mapping(meta_b, water_campaign, 'df_metadata.B', issues)
        if meta_b.get('scale_F_mode') not in (None, 'scalar'):
            issues.append('df_metadata.B must use scalar scale_F_mode')
        raw_meta_b_sf = meta_b.get('scale_F') if 'scale_F' in meta_b else None
        if not (_is_real_number(raw_meta_b_sf) and math.isclose(float(raw_meta_b_sf), water_gyroid_sf, rel_tol=1e-12, abs_tol=1e-15)):
            issues.append('df_metadata.B.scale_F must match calibrated hx.sf.water.Gyroid')
        if 'applied_cF' in meta_b:
            meta_app_cf = meta_b.get('applied_cF')
            if (not isinstance(meta_app_cf, Mapping)
                    or not (_is_real_number(meta_app_cf.get('min')) and _is_real_number(meta_app_cf.get('max')))
                    or float(meta_app_cf['min']) > float(meta_app_cf['max'])):
                issues.append('df_metadata.B.applied_cF requires finite min <= max')
            else:
                side_app_cf = side_b.get('applied_cF') if isinstance(side_b, Mapping) else None
                if isinstance(side_app_cf, Mapping):
                    for key in ('min', 'max'):
                        sv = side_app_cf.get(key)
                        if not (_is_real_number(sv) and math.isclose(
                                float(meta_app_cf[key]), float(sv), rel_tol=1e-12, abs_tol=1e-15)):
                            issues.append(f'df_metadata.B.applied_cF.{key} disagrees with df_application.B')
    if eff_b is not None:
        if eff_b.get('solved') is not True or eff_b.get('scale_F_mode') not in (None, 'scalar'):
            issues.append('effective_settings.flow.sides.B must be solved in scalar mode')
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
    df_meta=None,
    effective_settings=None,
    allow_descriptors: bool = False,
    strict_case: bool = False,
) -> tuple[bool, bool, list[str]]:
    """Audit Layer A (graded study) and Layer B (per-cell Rule C) provenance invariants."""
    _, layer_a, layer_b, issues = _audit_study_rule_c_core(
        params,
        design,
        shape,
        grid_dimension=grid_dimension,
        df_meta=df_meta,
        effective_settings=effective_settings,
        allow_descriptors=allow_descriptors,
        strict_case=strict_case,
    )
    return layer_a, layer_b, issues


def validate_forchheimer_scale_field(case, shape):
    """Enforce bidirectional consistency for graded study and per-cell side A Rule C fields."""
    _, _, issues = audit_rule_c_provenance(
        getattr(case, 'parameters', None),
        getattr(case, 'design_fields', None),
        shape,
        grid_dimension=getattr(case, 'grid', {}).get('dimension'),
        strict_case=True,
    )
    if issues:
        raise ValueError(issues[0])


def audit_study_rule_c(metadata, grid=None) -> tuple[str | None, bool, bool, list[str]]:
    """Audit Layer A/B graded study and Rule C provenance on result metadata."""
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
    return _audit_study_rule_c_core(
        params,
        meta.get('design_fields'),
        shape,
        grid_dimension=dim,
        df_meta=meta.get('df_metadata'),
        effective_settings=meta.get('effective_settings'),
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
    _, _, issues = audit_rule_c_provenance(
        meta.get('parameters'),
        meta.get('design_fields'),
        shape,
        grid_dimension=result.grid.get('dimension'),
        df_meta=meta.get('df_metadata'),
        effective_settings=meta.get('effective_settings'),
        allow_descriptors=allow_descriptors,
    )
    if issues:
        raise ValueError(issues[0])
    return result
