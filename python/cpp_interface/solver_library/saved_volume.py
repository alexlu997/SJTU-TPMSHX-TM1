"""Normalize a saved 3D case before the solver borrows its fields."""
from collections.abc import Mapping
import math
import os
import sys

import numpy as np

from tm1.data_types.compute_config import validate_enthalpy_algorithm, validate_simple_velocity_relaxation
from tm1.run_control.run_environment import require_f2_mode, run_environment
from .._native_values import (
    _normalize_float64 as array, bounded_index, count, geometry_topology, real_scalar,
)
from ..preparation_host import validate_saved_resources

_FLUIDS = ('air', 'water', 'sco2', 'co2')
_ALGORITHMS = ('legacy_h_fou', 'temperature_fou', 'temperature_sou')
_SIZE_MAX = sys.maxsize * 2 + 1


def number(value):
    return real_scalar(value, allow_nonfinite=True)


def _iteration_count(value, *, zero=False):
    return bounded_index(value, _SIZE_MAX, 'SIMPLE count is outside native size_t bounds',
                         minimum=0 if zero else 1)


def _grid_count(value):
    return bounded_index(value, _SIZE_MAX, 'grid count must be within size_t')


def _field(value, expected=None):
    arr = array(value)
    if expected is not None:
        arr = np.broadcast_to(arr, expected)
    return np.require(arr, requirements=['C', 'A'])


def _opening_mask(value):
    return np.require(np.asarray(value, dtype=np.float64), requirements=['C', 'A'])


def mesh_shape(case, module):
    """Check native 3D mesh inputs before using their physical grid dimensions."""
    def aligned(a):
        return (isinstance(a, np.ndarray) and a.dtype == np.float64 and a.dtype.isnative
                and a.flags.c_contiguous and a.flags.aligned)

    grid = case.grid
    try:
        if (type(grid['dimension']) is not int or grid['dimension'] != 3 or grid['length_unit'] != 'm'
                or tuple(grid['axis_order']) != ('x', 'y', 'z')):
            return None
        widths = (grid['dx'], grid['dy'], grid['dz'])
        edges = (grid['x_edges'], grid['y_edges'], grid['z_edges'])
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
        mappings = case.parameters['prepared']['axes']
        if not set(mappings).issubset('AB'):
            return None
        axes = []
        for side in 'AB':
            mapping = mappings.get(side)
            if mapping is None:
                axes.append(None)
                continue
            indices = (mapping['cross1_real_axis'], mapping['stream_real_axis'], mapping['cross2_real_axis'],
                       *mapping['solver_to_real_perm'])
            if len(indices) != 6 or any(type(x) is not int or x not in (0, 1, 2) for x in indices):
                return None
            axes.append(indices)
        if all(map(aligned, (*widths, *edges, *fields, *side_values))):
            if module.check_volume_mesh(widths, edges, tuple(map(float, values)), fields, side_values, tuple(axes)):
                return tuple(a.size for a in widths)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, AttributeError):
        pass
    return None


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


def _port(config):
    if config is None:
        return dict(direction=0, active=False, ends=((None, None, None, None), (None, None, None, None)))
    ends = tuple(
        tuple(
            None if config.get(end + '_' + name) is None
            else real_scalar(config.get(end + '_' + name), name=end + '_' + name, allow_nonfinite=True)
            for name in ('ctr', 'w', 'z_ctr', 'z_w')
        )
        for end in ('in', 'out')
    )
    return dict(direction=count(config.get('dir', 0), name='dir'), active=True, ends=ends)


def admit_options(cfg):
    """Validate early energy, model-h, convergence, and flow-admission options."""
    options = {}
    if 'enthalpy_algorithm' in cfg or 'enthalpy_temperature_tol_K' in cfg:
        algorithm = cfg.get('enthalpy_algorithm', 'temperature_sou')
        raw_tol = cfg.get('enthalpy_temperature_tol_K', 1e-8)
        validate_enthalpy_algorithm(algorithm, raw_tol)
        options['energy'] = (_ALGORITHMS.index(algorithm), number(raw_tol))
    _ = (cfg['fluid_type_A'], cfg['fluid_type_B'])
    if cfg.get('enthalpy_algorithm', 'temperature_sou') != 'temperature_sou':
        raise ValueError('invalid native full enthalpy defaults request')
    require_h = cfg.get('require_enthalpy_update_on_temperature', False)
    if type(require_h) is not bool:
        raise ValueError('require_enthalpy_update_on_temperature must be boolean')
    options['require_enthalpy_update_on_temperature'] = require_h
    model_h_names = ('model_h_max_iterations', 'model_h_temperature_tol_K', 'model_h_q_relative_tol')
    model_h_values = [cfg.get(name) for name in model_h_names]
    if any(value is not None for value in model_h_values):
        limit, t_tol, q_tol = model_h_values
        if limit is not None and (type(limit) is not int or not 0 < limit <= _SIZE_MAX):
            raise ValueError('model_h_max_iterations must be a positive size_t integer')
        for key, value in (('model_h_temperature_tol_K', t_tol), ('model_h_q_relative_tol', q_tol)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not np.isfinite(value) or value <= 0.):
                raise ValueError(f'{key} must be finite and positive')
        strict = require_h or any(cfg.get(name) is not None for name in (
            'ltne_enthalpy_coupled_energy_tol', 'ltne_enthalpy_equation_energy_tol'))
        if strict or any(cfg.get(name) is not None for name in (
                'ltne_enthalpy_outer', 'ltne_enthalpy_nsweep', 'ltne_enthalpy_omega', 'ltne_enthalpy_tol')):
            raise ValueError('model-h iteration controls cannot be combined with EOS controls')
        options['model_h'] = (limit or 0, float(t_tol or 0.), float(q_tol or 0.))
    for target, source in (('energy_coupled_tolerance', 'ltne_enthalpy_coupled_energy_tol'),
                           ('energy_equation_tolerance', 'ltne_enthalpy_equation_energy_tol')):
        value = cfg.get(source)
        if value is not None:
            options[target] = number(value)
    options['convergence_mode'] = require_f2_mode(
        cfg.get('convergence_mode') or run_environment(cfg, 'TPMSHX_CONV_MODE', 'f2'))
    options['use_anderson'] = bool(cfg.get('use_anderson', False))
    return options


def _uses_coupled_model_h(cfg, options):
    """Return True when the 3D thermal route executes coupled Model-H Newton-GMRES (including Nz=1)."""
    prepared = cfg['prepared']
    solve_b = cfg.get('fluid_B_cfg') is not None
    true_h = solve_b and (
        cfg.get('fluid_type_A') in ('sco2', 'co2') or cfg.get('fluid_type_B') in ('sco2', 'co2')
    )
    nz = int(prepared['Nz'])
    var_rho_cp = options.get('variable_rho_cp', True)
    conservative = options.get('conservative', True)
    force_cc = options.get('force_cell_centered', True)
    return (not true_h) and (nz == 1 or (var_rho_cp and solve_b and conservative) or ((not conservative) and force_cc))


def run_controls(options, cfg):
    """Add optional 3D solver controls to ``options`` after input admission."""
    prepared = cfg['prepared']
    outer = prepared['max_outer']
    if outer is not None:
        options['max_outer_ltne'] = _iteration_count(outer)
    iterations = cfg.get('max_iter_simple')
    if iterations is not None:
        options['max_iter_simple'] = _iteration_count(iterations)
    outer_tol = cfg.get('outer_tol_K')
    if outer_tol is not None:
        options['outer_tol_K'] = number(outer_tol)
    shooting = run_environment(cfg, 'TPMSHX_P_IN_SHOOT')
    if shooting is not None:
        options['pressure_shooting'] = shooting != '0'
    vrho = run_environment(cfg, 'TPMSHX_VAR_RHOCP')
    if vrho in ('0', '1'):
        options['variable_rho_cp'] = vrho == '1'
    elif 'variable_rho_cp' in cfg:
        options['variable_rho_cp'] = bool(cfg['variable_rho_cp'])
    for target, source in (
            ('conservative', 'conservative_ltne'), ('strict_mass_balance', 'strict_mass_balance'),
            ('force_cell_centered', 'force_cc_ltne'), ('refined_port_energy', 'port_wall_refine'),
            ('coarse_bootstrap', 'use_coarse_bootstrap'), ('adaptive_pressure_tolerance', 'use_adaptive_amg_tol'),
            ('track_momentum', 'track_momentum_residual')):
        if source in cfg:
            options[target] = bool(cfg[source])
    if not _uses_coupled_model_h(cfg, options):
        ltne_max_iter = prepared.get('ltne_max_iter')
        if ltne_max_iter is not None:
            options['thermal_iterations'] = _iteration_count(ltne_max_iter)
        if 'ltne_alpha_T' in cfg:
            options['thermal_relaxation'] = number(cfg['ltne_alpha_T'])
    local_pressure = run_environment(cfg, 'TPMSHX_SCO2_COMPRESSIBLE')
    if local_pressure is not None:
        options['sco2_local_pressure_a'] = local_pressure.lower() in ('1', 'true', 'yes')
    if 'coarse_bootstrap_max_iter' in cfg:
        options['coarse_iterations'] = _iteration_count(cfg['coarse_bootstrap_max_iter'])
    if 'envelope_mode' in cfg:
        options['envelope_mode'] = ('raise', 'warn', 'off').index(cfg['envelope_mode'])
    solid = cfg.get('T_s_init')
    if solid is not None:
        options['solid_seed_K'] = number(solid)
    relaxation = cfg.get('simple_velocity_relaxation')
    validate_simple_velocity_relaxation(relaxation)
    if relaxation is not None:
        options['simple_velocity_relaxation'] = number(relaxation)
    threshold = os.environ.get('TPMSHX_PARALLEL_THRESHOLD')
    if threshold is not None:
        options['parallel_threshold'] = min(max(0, int(threshold)), _SIZE_MAX)
    for name in ('mom_tol', 'mass_local_tol', 'mass_global_tol'):
        tolerance = cfg.get(name)
        if tolerance is not None:
            options[name] = number(tolerance)
    for target, source in (('energy_iterations', 'ltne_enthalpy_outer'), ('energy_sweeps', 'ltne_enthalpy_nsweep')):
        if source in cfg:
            options[target] = _iteration_count(cfg[source], zero=target == 'energy_sweeps')
    for target, source in (('energy_omega', 'ltne_enthalpy_omega'), ('energy_update_tolerance', 'ltne_enthalpy_tol')):
        if source in cfg:
            options[target] = number(cfg[source])
    return options


def request(cfg):
    """Keep optional 3D run controls absent until the native stage selects defaults."""
    return run_controls(admit_options(cfg), cfg)


def pack_input(case, shape, cell_mm, nu):
    """Build the core 3D geometry, field, side, and source buffers before run controls."""
    cfg = case.parameters
    prepared = cfg['prepared']
    grid = case.grid
    design = case.design_fields
    shape = tuple(count(n) for n in shape)
    topology = geometry_topology(cfg['tpms_type'])
    if topology not in (0, 1):
        raise ValueError(f"unsupported sCO2 Nu topology {cfg['tpms_type']!r} (code {topology})")
    if nu.mode == 'experimental':
        # Reject an unrepresentable saved coefficient before packing the remaining controls.
        number((nu.alpha_D, nu.alpha_G)[topology])
    widths = tuple(_field(grid['d' + axis]) for axis in 'xyz')
    thermal = cfg['thermal_geometry']
    spatial = bool(cfg.get('zone_grid_cells') or cfg.get('continuous_field'))
    geometry = thermal['fields' if spatial else 'uniform']
    fields = {
        target: _field(design[source], shape)
        for target, source in zip(
            ('epsilon', 'epsilon_a', 'epsilon_b', 'permeability', 'forchheimer', 'solid_conductivity', 'cell_length'),
            ('eps_arr', 'eps_A', 'eps_B', 'K_m2', 'cF_per_m', 'K_ss', 'L_field_m'),
        )
    }
    fields['area_density'] = _field(geometry['A_0'], shape if spatial else None)
    fields['hydraulic_diameter'] = _field(geometry['D_h'], shape if spatial else None)
    asymmetric = number(cfg.get('delta_levelset', 0.)) != 0.
    solve_b = cfg.get('fluid_B_cfg') is not None
    from tm1.data_types.persistence_validation import validate_forchheimer_scale_field

    validate_forchheimer_scale_field(case, shape)
    sides = []
    for label in 'AB':
        bc = cfg['fluid_' + label + '_cfg']
        axis = prepared['axes'][label] if bc is not None or label in prepared['axes'] else None
        openings = prepared['openings'][label] if bc is not None or label in prepared['openings'] else None
        correction = (cfg.get('df_application') or {}).get(label, {})
        rect = (0., 1., 0., 1.) if bc is None else (0., 0., 0., 0.)
        solver_axes = ((0, 1, 2) if axis is None
                       else tuple(count(axis[key + '_real_axis']) for key in ('cross1', 'stream', 'cross2')))
        if correction.get('scale_F_mode') == 'field':
            if label != 'A' or 'forchheimer_scale_A' not in design:
                raise ValueError('field scale_F_mode requires forchheimer_scale_A on side A')
            if correction.get('scale_F') is not None:
                raise ValueError('field scale_F_mode forbids scalar scale_F')
            scale_f_scalar = 1.0
            scale_f_field = _field(design['forchheimer_scale_A'], shape)
        else:
            if cfg.get('per_cell_hx_transfer') and label == 'B':
                if not isinstance(correction, Mapping) or 'scale_F' not in correction or correction['scale_F'] is None:
                    raise ValueError('per_cell_hx_transfer requires explicit numeric df_application.B.scale_F')
                raw_scale_f = correction['scale_F']
            else:
                raw_scale_f = correction.get('scale_F', 1.)
                if raw_scale_f is None:
                    raise ValueError(f'scalar scale_F_mode for side {label} requires numeric scale_F')
            scale_f_scalar = number(raw_scale_f)
            scale_f_field = None
        sides.append(dict(
            fluid=_FLUIDS.index(cfg['fluid_type_' + label]),
            direction=3 if bc is None else count(bc['dir']),
            solver_axes=solver_axes,
            state=tuple(map(number, (cfg['T_in' + label], cfg['P_in' + label], cfg['u_' + label]))),
            inlet_rectangle=rect,
            outlet_rectangle=rect,
            inlet_opening=_opening_mask(np.empty(0) if openings is None else openings['inlet']),
            outlet_opening=_opening_mask(np.empty(0) if openings is None else openings['outlet']),
            scales=(number(correction.get('scale_K', 1.)), scale_f_scalar, number(cfg.get('disp_C_' + label, 0.))),
            heat_transfer_geometry=(tuple(map(number, thermal['side_geometry'][label])) if asymmetric
                                    else (1., 1., 1., 1.)),
            forchheimer_scale_field=scale_f_field,
        ))
    sources = tuple(_field(cfg.get('mms_S_' + s + '_field', np.empty(0))) for s in ('A', 'B', 's'))
    return dict(
        shape=shape,
        widths=widths,
        fields=fields,
        reference_head=(number(cell_mm * 1e-3), number(prepared['geometry']['D_h'])),
        topology=topology,
        spatial=spatial,
        asymmetric=asymmetric,
        solve_b=solve_b,
        sides=tuple(sides),
        sources=sources,
    )


def _verify_packed_sides(case, sides, shape, *, fields=None):
    """Verify packed side inputs match validated case scale-field, K_m2, and water-scalar contracts."""
    from tm1.data_types.persistence_validation import forchheimer_scale_digest
    from tm1.model_configs.model_parameters import load_preparation_df_parameters

    if not isinstance(sides, (tuple, list)) or len(sides) != 2:
        raise ValueError('packed saved 3D data requires two sides')
    cfg = case.parameters
    field_mode = bool(cfg.get('per_cell_hx_transfer', False))
    study_active = bool(
        field_mode or cfg.get('graded_t_study') or cfg.get('graded_l_study')
        or cfg.get('graded_lt_sensitivity_study')
    )
    side_a, side_b = sides[0], sides[1]
    field_a = side_a.get('forchheimer_scale_field')
    field_b = side_b.get('forchheimer_scale_field')
    if field_b is not None and np.asarray(field_b).size != 0:
        raise ValueError('packed side B forbids forchheimer_scale_field')
    if study_active:
        for label, side_row in (('A', side_a), ('B', side_b)):
            if not math.isclose(number(side_row['scales'][0]), 1.0, rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(f'packed side {label} in graded study mode requires scale_K=1.0')
        if fields is not None:
            packed_k = fields.get('permeability')
            expected_k = np.asarray(case.design_fields['K_m2'], dtype=np.float64)
            if packed_k is None:
                raise ValueError('packed study case requires permeability field')
            arr_k = np.asarray(packed_k)
            if arr_k.dtype.kind != 'f' or arr_k.shape != tuple(shape) or not np.array_equal(arr_k, expected_k):
                raise ValueError('packed permeability disagrees with validated case K_m2 field')
    if not field_mode:
        if field_a is not None and np.asarray(field_a).size != 0:
            raise ValueError('scalar scale_F_mode forbids packed forchheimer_scale_field on side A')
        if study_active:
            app_map = cfg.get('df_application') or {}
            app_a = app_map.get('A') if isinstance(app_map, Mapping) else None
            if isinstance(app_a, Mapping) and app_a.get('sensitivity_variant') == 'scalar_sf_const_air':
                water_sf = float(load_preparation_df_parameters()['hx']['sf']['water']['Gyroid'])
                if not math.isclose(number(side_a['scales'][1]), number(app_a.get('scale_F')), rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError('packed side A scalar_sf_const_air scale_F disagrees with df_application.A')
                if not math.isclose(number(side_b['scales'][1]), water_sf, rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError('packed side B scalar_sf_const_air scale_F disagrees with calibrated hx.sf.water.Gyroid')
            else:
                for label, side_row in (('A', side_a), ('B', side_b)):
                    if not math.isclose(number(side_row['scales'][1]), 1.0, rel_tol=0.0, abs_tol=1e-15):
                        raise ValueError(f'packed side {label} in cfd_smooth study mode requires scale_F=1.0')
        return
    if field_a is None:
        raise ValueError('per_cell_hx_transfer requires packed forchheimer_scale_field on side A')
    arr_a = np.asarray(field_a)
    expected_a = np.asarray(case.design_fields['forchheimer_scale_A'], dtype=np.float64)
    if arr_a.dtype.kind != 'f' or arr_a.shape != tuple(shape) or not np.array_equal(arr_a, expected_a):
        raise ValueError('packed side A forchheimer_scale_field disagrees with validated case field')
    recorded_sha = ((cfg.get('df_application') or {}).get('A') or {}).get('scale_F_sha256')
    if forchheimer_scale_digest(arr_a) != recorded_sha:
        raise ValueError('packed side A forchheimer_scale_field digest disagrees with df_application.A')
    if number(side_a['scales'][1]) != 1.0:
        raise ValueError('packed side A in field mode requires neutral scalar scale_F=1.0')
    water_sf = float(load_preparation_df_parameters()['hx']['sf']['water']['Gyroid'])
    if not math.isclose(number(side_b['scales'][1]), water_sf, rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError('packed side B scale_F disagrees with calibrated hx.sf.water.Gyroid')


def finish_saved_case(case, data, cell_mm, wall_mm, nu):
    """Attach saved-case evidence, model resources, and axis maps after run controls."""
    from tm1.data_types.persistence_validation import validate_forchheimer_scale_field

    validate_forchheimer_scale_field(case, data['shape'])
    expected_solve_b = case.parameters.get('fluid_B_cfg') is not None
    packed_solve_b = data.get('solve_b')
    if type(packed_solve_b) is not bool or packed_solve_b is not expected_solve_b:
        raise ValueError('packed solve_b disagrees with validated case fluid_B_cfg')
    if case.parameters.get('per_cell_hx_transfer') and packed_solve_b is not True:
        raise ValueError('per_cell_hx_transfer requires solve_b=True')
    _verify_packed_sides(case, data['sides'], data['shape'], fields=data['fields'])
    cfg = case.parameters
    prepared = cfg['prepared']
    ranges = _ranges(case.metadata.get('applicability_inputs', ()))
    notices = tuple(case.metadata['notices'])
    raw_eps = cfg['eps']
    fields = dict(data['fields'])
    fields['wall_thickness_m'] = _field(case.design_fields['t_field_m'])
    reference = (*data['reference_head'], number(cell_mm), number(wall_mm), number(raw_eps))
    resources = validate_saved_resources(case, nu)
    df_mode = int(cfg.get('df_mode', 'cfd_smooth') == 'experimental')
    lengths = tuple(number(cfg[key]) for key in ('L', 'H', 'Lz'))
    design_mode = {'uniform': 0, 'xy_extruded': 1, 'continuous_xy_extruded': 1,
                   'continuous_xyz': 2}.get(case.metadata['design_mode'], 3)
    have_z_controls = 'n_ctrl_z' in (cfg.get('continuous_field') or {})
    axes_records = []
    for label in 'AB':
        bc = cfg['fluid_' + label + '_cfg']
        if bc is not None and count(bc['dir']) not in range(6):
            raise ValueError(f'prepared fluid {label} direction is invalid')
        port = _port(bc)
        record = dict(port=port)
        if port['active']:
            axis = prepared['axes'][label]
            raw_reverse = axis['is_reverse']
            if not isinstance(raw_reverse, (bool, int, np.bool_, np.integer)) or raw_reverse not in (0, 1):
                raise ValueError(f'prepared fluid {label} reverse direction is invalid')
            reverse = int(raw_reverse)
            perm = tuple(count(item) for item in axis['solver_to_real_perm'])
            if (len(perm) != 3 or any(item not in range(3) for item in perm)
                    or any(count(axis[name + '_real_axis']) not in range(3) for name in ('cross1', 'stream', 'cross2'))):
                raise ValueError(f'prepared fluid {label} axis permutation is invalid')
            axis_widths = []
            counts, solver_counts, axis_lengths, solver_lengths = [], [], [], []
            for i, name in enumerate(('cross1', 'stream', 'cross2')):
                width = _field(axis['d' + name])
                if width.ndim != 1:
                    raise ValueError(f'prepared fluid {label} axis widths disagree with grid')
                axis_widths.append(width)
                counts.append(_grid_count(axis['N_' + name]))
                axis_lengths.append(number(axis['L_' + name]))
                solver_counts.append(_grid_count(axis['solver_init']['N' + 'xyz'[i]]))
                solver_lengths.append(number(axis['solver_init']['L' + 'xyz'[i]]))
            record.update(
                reverse=reverse,
                solver_to_real=perm,
                counts=tuple(counts),
                solver_counts=tuple(solver_counts),
                lengths=tuple(axis_lengths),
                solver_lengths=tuple(solver_lengths),
                widths=tuple(axis_widths),
            )
        axes_records.append(record)
    return dict(
        shape=data['shape'],
        widths=data['widths'],
        fields=fields,
        reference=reference,
        lengths=lengths,
        topology=data['topology'],
        spatial=data['spatial'],
        asymmetric=data['asymmetric'],
        solve_b=data['solve_b'],
        df_mode=df_mode,
        design_mode=design_mode,
        have_z_controls=have_z_controls,
        sides=data['sides'],
        axes=tuple(axes_records),
        sources=data['sources'],
        models=tuple((name, version, parameter, _nu(model_nu) if model_nu is not None else None)
                     for name, version, parameter, model_nu in resources),
        nu=_nu(nu),
        notices=notices,
        ranges=ranges,
        inlet_recorded='applicability_inputs' in case.metadata,
    )


def saved_case(case, shape, cell_mm, wall_mm, nu):
    """Build the normalized dictionary for tests and support tools only.

    Production code calls ``pack_input``, ``run_controls``, and
    ``finish_saved_case`` separately to preserve error order.
    """
    return finish_saved_case(case, pack_input(case, shape, cell_mm, nu), cell_mm, wall_mm, nu)
