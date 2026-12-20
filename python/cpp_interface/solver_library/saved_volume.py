from collections.abc import Mapping
import math, os, sys
import numpy as np
from tm1.data_types.compute_config import validate_enthalpy_algorithm, validate_simple_velocity_relaxation
from tm1.run_control.run_environment import require_f2_mode, run_environment
from .._native_values import _normalize_float64 as array, bounded_index, count, geometry_topology, real_scalar
from ..preparation_host import validate_saved_resources

_FLUIDS = ('air', 'water', 'sco2', 'co2')
_ALGORITHMS = ('legacy_h_fou', 'temperature_fou', 'temperature_sou')
_SIZE_MAX = sys.maxsize * 2 + 1
def number(value): return real_scalar(value, allow_nonfinite=True)
def _iteration_count(v, *, zero=False): return bounded_index(v, _SIZE_MAX, 'SIMPLE count is outside native size_t bounds', minimum=0 if zero else 1)
def _grid_count(v): return bounded_index(v, _SIZE_MAX, 'grid count must be within size_t')
def _field(v, expected=None):
    arr = array(v)
    return np.require(arr if expected is None else np.broadcast_to(arr, expected), requirements=['C', 'A'])
def _opening_mask(v): return np.require(np.asarray(v, dtype=np.float64), requirements=['C', 'A'])

def mesh_shape(case, module):
    aligned = lambda a: isinstance(a, np.ndarray) and a.dtype == np.float64 and a.dtype.isnative and a.flags.c_contiguous and a.flags.aligned
    grid = case.grid
    try:
        if type(grid['dimension']) is not int or grid['dimension'] != 3 or grid['length_unit'] != 'm' or tuple(grid['axis_order']) != ('x', 'y', 'z'):
            return None
        widths, edges = (grid['dx'], grid['dy'], grid['dz']), (grid['x_edges'], grid['y_edges'], grid['z_edges'])
        thermal = case.parameters['thermal_geometry']
        if 'air_bulk_hv' in thermal and not (isinstance(thermal['air_bulk_hv'], Mapping) and not thermal['air_bulk_hv']): return None
        keys = ('A_0', 'D_h', 'epsilon')
        values = tuple(thermal['uniform'][k] for k in keys) + (thermal['split_A'],)
        if any(type(x) not in (float, np.float16, np.float32, np.float64) for x in values): return None
        fields = () if thermal['fields'] is None else tuple(thermal['fields'][k] for k in keys)
        sides = thermal['side_geometry']
        if sides is not None and set(sides) != {'A', 'B'}: return None
        side_values = () if sides is None else (sides['A'], sides['B'])
        mappings = case.parameters['prepared']['axes']
        if not set(mappings).issubset('AB'): return None
        axes = []
        for s in 'AB':
            if (m := mappings.get(s)) is None: axes.append(None); continue
            idx = (m['cross1_real_axis'], m['stream_real_axis'], m['cross2_real_axis'], *m['solver_to_real_perm'])
            if len(idx) != 6 or any(type(x) is not int or x not in (0, 1, 2) for x in idx): return None
            axes.append(idx)
        if all(map(aligned, (*widths, *edges, *fields, *side_values))):
            if module.check_volume_mesh(widths, edges, tuple(map(float, values)), fields, side_values, tuple(axes)):
                return tuple(a.size for a in widths)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, AttributeError):
        pass
    return None
def _nu(s):
    return (s.mode == 'experimental', tuple(None if x is None else number(x) for x in (s.alpha_D, s.alpha_G)),
            s.parameter_version, s.source, s.applicability)
def _ranges(rows):
    values = []
    for row in rows:
        if type(row['captured']) is not bool: raise ValueError('range evidence requires an explicit capture flag')
        shape = tuple(count(v) for v in row['shape'])
        rec = dict(source=tuple(row['source']), shape=shape, bounds=tuple(map(number, row['bounds'])),
                   captured=row['captured'], **{k: row[k] for k in ('side', 'stage', 'layout', 'quantity', 'unit')})
        if row['captured']:
            rec['counts'] = tuple(count(row[k]) for k in ('low', 'high', 'size', 'nonfinite'))
            if row['minimum'] is not None:
                for k in ('minimum', 'maximum'):
                    sc, idx = row[k]
                    rec[k] = (number(sc), int(np.ravel_multi_index(tuple(count(i) for i in idx), shape)))
        values.append(rec)
    return values
def _port(cfg):
    if cfg is None: return dict(direction=0, active=False, ends=((None, None, None, None), (None, None, None, None)))
    ends = tuple(tuple(None if cfg.get(f'{e}_{n}') is None else real_scalar(cfg.get(f'{e}_{n}'), name=f'{e}_{n}', allow_nonfinite=True)
                       for n in ('ctr', 'w', 'z_ctr', 'z_w')) for e in ('in', 'out'))
    return dict(direction=count(cfg.get('dir', 0), name='dir'), active=True, ends=ends)

def admit_options(cfg):
    options = {}
    if 'enthalpy_algorithm' in cfg or 'enthalpy_temperature_tol_K' in cfg:
        alg, raw_tol = cfg.get('enthalpy_algorithm', 'temperature_sou'), cfg.get('enthalpy_temperature_tol_K', 1e-8)
        validate_enthalpy_algorithm(alg, raw_tol)
        options['energy'] = (_ALGORITHMS.index(alg), number(raw_tol))
    _ = (cfg['fluid_type_A'], cfg['fluid_type_B'])
    if cfg.get('enthalpy_algorithm', 'temperature_sou') != 'temperature_sou':
        raise ValueError('invalid native full enthalpy defaults request')
    require_h = cfg.get('require_enthalpy_update_on_temperature', False)
    if type(require_h) is not bool: raise ValueError('require_enthalpy_update_on_temperature must be boolean')
    options['require_enthalpy_update_on_temperature'] = require_h
    mh_vals = [cfg.get(n) for n in ('model_h_max_iterations', 'model_h_temperature_tol_K', 'model_h_q_relative_tol')]
    if any(v is not None for v in mh_vals):
        limit, t_tol, q_tol = mh_vals
        if limit is not None and (type(limit) is not int or not 0 < limit <= _SIZE_MAX):
            raise ValueError('model_h_max_iterations must be a positive size_t integer')
        for k, v in (('model_h_temperature_tol_K', t_tol), ('model_h_q_relative_tol', q_tol)):
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0.):
                raise ValueError(f'{k} must be finite and positive')
        eos_keys = ('ltne_enthalpy_coupled_energy_tol', 'ltne_enthalpy_equation_energy_tol',
                    'ltne_enthalpy_outer', 'ltne_enthalpy_nsweep', 'ltne_enthalpy_omega', 'ltne_enthalpy_tol')
        if require_h or any(cfg.get(k) is not None for k in eos_keys):
            raise ValueError('model-h iteration controls cannot be combined with EOS controls')
        options['model_h'] = (limit or 0, float(t_tol or 0.), float(q_tol or 0.))
    for target, src in (('energy_coupled_tolerance', 'ltne_enthalpy_coupled_energy_tol'),
                        ('energy_equation_tolerance', 'ltne_enthalpy_equation_energy_tol')):
        if (val := cfg.get(src)) is not None: options[target] = number(val)
    options['convergence_mode'] = require_f2_mode(cfg.get('convergence_mode') or 'f2')
    options['use_anderson'] = bool(cfg.get('use_anderson', False))
    return options
def _uses_coupled_model_h(cfg, options):
    solve_b = cfg.get('fluid_B_cfg') is not None
    true_h = solve_b and (cfg.get('fluid_type_A') in ('sco2', 'co2') or cfg.get('fluid_type_B') in ('sco2', 'co2'))
    var_rho_cp, conservative = options.get('variable_rho_cp', True), options.get('conservative', True)
    return (not true_h) and (int(cfg['prepared']['Nz']) == 1 or (var_rho_cp and solve_b and conservative)
                             or ((not conservative) and options.get('force_cell_centered', True)))

def run_controls(options, cfg):
    prepared = cfg['prepared']
    if (v := prepared['max_outer']) is not None: options['max_outer_ltne'] = _iteration_count(v)
    if (v := cfg.get('max_iter_simple')) is not None: options['max_iter_simple'] = _iteration_count(v)
    if (v := run_environment(cfg, 'TPMSHX_P_IN_SHOOT')) is not None: options['pressure_shooting'] = v != '0'
    vrho = run_environment(cfg, 'TPMSHX_VAR_RHOCP')
    if vrho in ('0', '1'): options['variable_rho_cp'] = vrho == '1'
    elif 'variable_rho_cp' in cfg: options['variable_rho_cp'] = bool(cfg['variable_rho_cp'])
    for target, src in (('conservative', 'conservative_ltne'), ('strict_mass_balance', 'strict_mass_balance'),
                        ('force_cell_centered', 'force_cc_ltne'), ('refined_port_energy', 'port_wall_refine'),
                        ('coarse_bootstrap', 'use_coarse_bootstrap'), ('adaptive_pressure_tolerance', 'use_adaptive_amg_tol'),
                        ('track_momentum', 'track_momentum_residual')):
        if src in cfg: options[target] = bool(cfg[src])
    if not _uses_coupled_model_h(cfg, options):
        if (v := prepared.get('ltne_max_iter')) is not None: options['thermal_iterations'] = _iteration_count(v)
        if 'ltne_alpha_T' in cfg: options['thermal_relaxation'] = number(cfg['ltne_alpha_T'])
    if (v := run_environment(cfg, 'TPMSHX_SCO2_COMPRESSIBLE')) is not None:
        options['sco2_local_pressure_a'] = v.lower() in ('1', 'true', 'yes')
    if 'coarse_bootstrap_max_iter' in cfg: options['coarse_iterations'] = _iteration_count(cfg['coarse_bootstrap_max_iter'])
    if 'envelope_mode' in cfg: options['envelope_mode'] = ('raise', 'warn', 'off').index(cfg['envelope_mode'])
    relaxation = cfg.get('simple_velocity_relaxation')
    validate_simple_velocity_relaxation(relaxation)
    if (v := os.environ.get('TPMSHX_PARALLEL_THRESHOLD')) is not None:
        options['parallel_threshold'] = min(max(0, int(v)), _SIZE_MAX)
    for target, src in (('outer_tol_K', 'outer_tol_K'), ('solid_seed_K', 'T_s_init'),
                        ('simple_velocity_relaxation', 'simple_velocity_relaxation'),
                        ('mom_tol', 'mom_tol'), ('mass_local_tol', 'mass_local_tol'), ('mass_global_tol', 'mass_global_tol')):
        if (v := cfg.get(src)) is not None: options[target] = number(v)
    for target, src in (('energy_iterations', 'ltne_enthalpy_outer'), ('energy_sweeps', 'ltne_enthalpy_nsweep')):
        if src in cfg: options[target] = _iteration_count(cfg[src], zero=target == 'energy_sweeps')
    for target, src in (('energy_omega', 'ltne_enthalpy_omega'), ('energy_update_tolerance', 'ltne_enthalpy_tol')):
        if src in cfg: options[target] = number(cfg[src])
    return options
def request(cfg): return run_controls(admit_options(cfg), cfg)

def pack_input(case, shape, cell_mm, nu):
    from tm1.data_types.persistence_validation import validate_forchheimer_scale_field
    cfg, grid, design = case.parameters, case.grid, case.design_fields
    prepared, shape = cfg['prepared'], tuple(count(n) for n in shape)
    topology = geometry_topology(cfg['tpms_type'])
    if topology not in (0, 1): raise ValueError(f"unsupported sCO2 Nu topology {cfg['tpms_type']!r} (code {topology})")
    if nu.mode == 'experimental': number((nu.alpha_D, nu.alpha_G)[topology])
    widths, thermal = tuple(_field(grid['d' + ax]) for ax in 'xyz'), cfg['thermal_geometry']
    spatial = bool(cfg.get('zone_grid_cells') or cfg.get('continuous_field'))
    geom = thermal['fields' if spatial else 'uniform']
    fields = {t: _field(design[s], shape) for t, s in zip(
        ('epsilon', 'epsilon_a', 'epsilon_b', 'permeability', 'forchheimer', 'solid_conductivity', 'cell_length'),
        ('eps_arr', 'eps_A', 'eps_B', 'K_m2', 'cF_per_m', 'K_ss', 'L_field_m'))}
    fields.update(area_density=_field(geom['A_0'], shape if spatial else None),
                  hydraulic_diameter=_field(geom['D_h'], shape if spatial else None))
    asymmetric, solve_b = number(cfg.get('delta_levelset', 0.)) != 0., cfg.get('fluid_B_cfg') is not None
    validate_forchheimer_scale_field(case, shape)
    sides = []
    for lbl in 'AB':
        bc = cfg['fluid_' + lbl + '_cfg']
        axis = prepared['axes'][lbl] if bc is not None or lbl in prepared['axes'] else None
        openings = prepared['openings'][lbl] if bc is not None or lbl in prepared['openings'] else None
        corr = (cfg.get('df_application') or {}).get(lbl, {})
        rect = (0., 1., 0., 1.) if bc is None else (0., 0., 0., 0.)
        solver_axes = (0, 1, 2) if axis is None else tuple(count(axis[k + '_real_axis']) for k in ('cross1', 'stream', 'cross2'))
        if corr.get('scale_F_mode') == 'field':
            if lbl != 'A' or 'forchheimer_scale_A' not in design: raise ValueError('field scale_F_mode requires forchheimer_scale_A on side A')
            if corr.get('scale_F') is not None: raise ValueError('field scale_F_mode forbids scalar scale_F')
            sf_scalar, sf_field = 1.0, _field(design['forchheimer_scale_A'], shape)
        else:
            if cfg.get('per_cell_hx_transfer') and lbl == 'B':
                if not isinstance(corr, Mapping) or corr.get('scale_F') is None:
                    raise ValueError('per_cell_hx_transfer requires explicit numeric df_application.B.scale_F')
                raw_sf = corr['scale_F']
            else:
                if (raw_sf := corr.get('scale_F', 1.)) is None:
                    raise ValueError(f'scalar scale_F_mode for side {lbl} requires numeric scale_F')
            sf_scalar, sf_field = number(raw_sf), None
        sides.append(dict(
            fluid=_FLUIDS.index(cfg['fluid_type_' + lbl]), direction=3 if bc is None else count(bc['dir']),
            solver_axes=solver_axes, state=tuple(map(number, (cfg['T_in' + lbl], cfg['P_in' + lbl], cfg['u_' + lbl]))),
            inlet_rectangle=rect, outlet_rectangle=rect,
            inlet_opening=_opening_mask(np.empty(0) if openings is None else openings['inlet']),
            outlet_opening=_opening_mask(np.empty(0) if openings is None else openings['outlet']),
            scales=(number(corr.get('scale_K', 1.)), sf_scalar, number(cfg.get('disp_C_' + lbl, 0.))),
            heat_transfer_geometry=tuple(map(number, thermal['side_geometry'][lbl])) if asymmetric else (1., 1., 1., 1.),
            forchheimer_scale_field=sf_field))
    return dict(shape=shape, widths=widths, fields=fields,
                reference_head=(number(cell_mm * 1e-3), number(prepared['geometry']['D_h'])),
                topology=topology, spatial=spatial, asymmetric=asymmetric, solve_b=solve_b, sides=tuple(sides),
                sources=tuple(_field(cfg.get('mms_S_' + s + '_field', np.empty(0))) for s in ('A', 'B', 's')))

def _verify_packed_sides(case, sides, shape, *, fields=None):
    from tm1.data_types.persistence_validation import forchheimer_scale_digest
    from tm1.model_configs.model_parameters import load_preparation_df_parameters
    if not isinstance(sides, (tuple, list)) or len(sides) != 2: raise ValueError('packed saved 3D data requires two sides')
    cfg, (side_a, side_b) = case.parameters, sides
    field_mode = bool(cfg.get('per_cell_hx_transfer', False))
    study_active = bool(field_mode or cfg.get('graded_t_study') or cfg.get('graded_l_study') or cfg.get('graded_lt_sensitivity_study'))
    field_a, field_b = side_a.get('forchheimer_scale_field'), side_b.get('forchheimer_scale_field')
    if field_b is not None and np.asarray(field_b).size != 0: raise ValueError('packed side B forbids forchheimer_scale_field')
    def _chk_close(val, target, msg, rel=0.0):
        if not math.isclose(number(val), target, rel_tol=rel, abs_tol=1e-15): raise ValueError(msg)
    def _chk_field(val, key, msg):
        arr = np.asarray(val)
        if arr.dtype.kind != 'f' or arr.shape != tuple(shape) or not np.array_equal(arr, np.asarray(case.design_fields[key], dtype=np.float64)):
            raise ValueError(msg)
        return arr
    if study_active:
        for lbl, row in (('A', side_a), ('B', side_b)):
            _chk_close(row['scales'][0], 1.0, f'packed side {lbl} in graded study mode requires scale_K=1.0')
        if fields is not None:
            if (packed_k := fields.get('permeability')) is None: raise ValueError('packed study case requires permeability field')
            _chk_field(packed_k, 'K_m2', 'packed permeability disagrees with validated case K_m2 field')
    if not field_mode:
        if field_a is not None and np.asarray(field_a).size != 0:
            raise ValueError('scalar scale_F_mode forbids packed forchheimer_scale_field on side A')
        if study_active:
            app_map = cfg.get('df_application') or {}
            app_a = app_map.get('A') if isinstance(app_map, Mapping) else None
            if isinstance(app_a, Mapping) and app_a.get('sensitivity_variant') == 'scalar_sf_const_air':
                water_sf = float(load_preparation_df_parameters()['hx']['sf']['water']['Gyroid'])
                _chk_close(side_a['scales'][1], number(app_a.get('scale_F')), 'packed side A scalar_sf_const_air scale_F disagrees with df_application.A', 1e-12)
                _chk_close(side_b['scales'][1], water_sf, 'packed side B scalar_sf_const_air scale_F disagrees with calibrated hx.sf.water.Gyroid', 1e-12)
            else:
                for lbl, row in (('A', side_a), ('B', side_b)):
                    _chk_close(row['scales'][1], 1.0, f'packed side {lbl} in cfd_smooth study mode requires scale_F=1.0')
        return
    if field_a is None: raise ValueError('per_cell_hx_transfer requires packed forchheimer_scale_field on side A')
    arr_a = _chk_field(field_a, 'forchheimer_scale_A', 'packed side A forchheimer_scale_field disagrees with validated case field')
    if forchheimer_scale_digest(arr_a) != ((cfg.get('df_application') or {}).get('A') or {}).get('scale_F_sha256'):
        raise ValueError('packed side A forchheimer_scale_field digest disagrees with df_application.A')
    if number(side_a['scales'][1]) != 1.0: raise ValueError('packed side A in field mode requires neutral scalar scale_F=1.0')
    water_sf = float(load_preparation_df_parameters()['hx']['sf']['water']['Gyroid'])
    _chk_close(side_b['scales'][1], water_sf, 'packed side B scale_F disagrees with calibrated hx.sf.water.Gyroid', 1e-12)

def finish_saved_case(case, data, cell_mm, wall_mm, nu):
    from tm1.data_types.persistence_validation import validate_forchheimer_scale_field
    validate_forchheimer_scale_field(case, data['shape'])
    cfg = case.parameters
    expected_solve_b, packed_solve_b = cfg.get('fluid_B_cfg') is not None, data.get('solve_b')
    if type(packed_solve_b) is not bool or packed_solve_b is not expected_solve_b:
        raise ValueError('packed solve_b disagrees with validated case fluid_B_cfg')
    if cfg.get('per_cell_hx_transfer') and packed_solve_b is not True:
        raise ValueError('per_cell_hx_transfer requires solve_b=True')
    _verify_packed_sides(case, data['sides'], data['shape'], fields=data['fields'])
    prepared, resources = cfg['prepared'], validate_saved_resources(case, nu)
    axes_records = []
    for lbl in 'AB':
        bc = cfg['fluid_' + lbl + '_cfg']
        if bc is not None and count(bc['dir']) not in range(6): raise ValueError(f'prepared fluid {lbl} direction is invalid')
        port = _port(bc)
        rec = dict(port=port)
        if port['active']:
            axis = prepared['axes'][lbl]
            raw_rev = axis['is_reverse']
            if not isinstance(raw_rev, (bool, int, np.bool_, np.integer)) or raw_rev not in (0, 1):
                raise ValueError(f'prepared fluid {lbl} reverse direction is invalid')
            perm = tuple(count(i) for i in axis['solver_to_real_perm'])
            names = ('cross1', 'stream', 'cross2')
            if len(perm) != 3 or any(i not in range(3) for i in perm) or any(count(axis[n + '_real_axis']) not in range(3) for n in names):
                raise ValueError(f'prepared fluid {lbl} axis permutation is invalid')
            widths = tuple(_field(axis['d' + n]) for n in names)
            if any(w.ndim != 1 for w in widths): raise ValueError(f'prepared fluid {lbl} axis widths disagree with grid')
            rec.update(reverse=int(raw_rev), solver_to_real=perm, widths=widths,
                       counts=tuple(_grid_count(axis['N_' + n]) for n in names),
                       solver_counts=tuple(_grid_count(axis['solver_init']['N' + c]) for c in 'xyz'),
                       lengths=tuple(number(axis['L_' + n]) for n in names),
                       solver_lengths=tuple(number(axis['solver_init']['L' + c]) for c in 'xyz'))
        axes_records.append(rec)
    return dict(
        shape=data['shape'], widths=data['widths'],
        fields={**data['fields'], 'wall_thickness_m': _field(case.design_fields['t_field_m'])},
        reference=(*data['reference_head'], number(cell_mm), number(wall_mm), number(cfg['eps'])),
        lengths=tuple(number(cfg[k]) for k in ('L', 'H', 'Lz')),
        topology=data['topology'], spatial=data['spatial'], asymmetric=data['asymmetric'], solve_b=data['solve_b'],
        df_mode=int(cfg.get('df_mode', 'cfd_smooth') == 'experimental'),
        design_mode={'uniform': 0, 'xy_extruded': 1, 'continuous_xy_extruded': 1, 'continuous_xyz': 2}.get(case.metadata['design_mode'], 3),
        have_z_controls='n_ctrl_z' in (cfg.get('continuous_field') or {}),
        sides=data['sides'], axes=tuple(axes_records), sources=data['sources'],
        models=tuple((n, v, p, _nu(mn) if mn is not None else None) for n, v, p, mn in resources),
        nu=_nu(nu), notices=tuple(case.metadata['notices']),
        ranges=_ranges(case.metadata.get('applicability_inputs', ())),
        inlet_recorded='applicability_inputs' in case.metadata)
def saved_case(case, shape, cell_mm, wall_mm, nu):
    return finish_saved_case(case, pack_input(case, shape, cell_mm, nu), cell_mm, wall_mm, nu)
