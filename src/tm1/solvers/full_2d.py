from collections.abc import Mapping
from contextlib import nullcontext
from copy import deepcopy
from uuid import uuid4
import numpy as np
from tm1.cpp_interface import full_2d_stage
from tm1.data_types.case_data import resolved_input_record
from tm1.data_types.compute_config import ComputeConfig, _checked_saved_2d_settings
from tm1.data_types.field_result import FieldResult, execution_record
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.data_types.persistence_validation import validate_grid, validate_thermal_geometry
from tm1.data_types.portable_data import mutable_data
from tm1.physical_models.zone_config import Zone, ZoneConfig
from tm1.physical_models.zone_units import _legacy_zone_units
from tm1.run_control.cancellation import CancelledError
from tm1.run_control.module_ports import RunControl
from tm1.run_control.run_warnings import current_warnings, merge_warnings, replay_sco2_notices, warning_messages, warning_scope
from .physical_ledger import ports_complete
from .stage_execution import closure_diagnostics, link_execution

_TOPOLOGIES = ('Diamond', 'Gyroid')
_TRUE_H_KEYS = ('exit_reason', 'enthalpy_clip_counts', 'effective_settings', 'coupled_energy_balance',
                'equation_energy_balance', 'energy_algorithm', 'energy_algorithm_version', 'temperature_update_K')
def execution_grid(case, checked_shape=None):
    if case.grid.get('dimension') != 2: raise ValueError('2D execution requires a prepared 2D grid')
    if missing := {'thermal_geometry', 'flow_inputs'} - case.parameters.keys():
        raise ValueError(f'incomplete prepared 2D execution data: {sorted(missing)}')
    return checked_shape if checked_shape is not None else validate_grid(case.grid)
def _can_pack_settings(settings):
    if not isinstance(settings, dict) or 'domain' in settings: return False
    mode = settings.get('df_mode', 'cfd_smooth')
    if type(mode) is not str or mode != 'experimental': return type(mode) is str
    geom, fa, fb = settings.get('geometry'), settings.get('fluid_A'), settings.get('fluid_B')
    if not all(type(part) is dict for part in (geom, fa, fb)): return False
    if type(geom.get('tpms')) is not str or geom['tpms'] not in _TOPOLOGIES: return False
    if not all(type(geom.get(k)) in (int, float) for k in ('L_dom_m', 'H_dom_m', 'L_cell_mm', 't_wall_mm', 'delta_levelset')):
        return False
    if geom.get('Lz_m') is not None and type(geom['Lz_m']) not in (int, float): return False
    return all(type(f.get('type')) is str and f['type'] in ('air', 'water', 'sco2', 'co2')
               and (f.get('mass_flow_kg_s') is not None or type(f.get('u_mps')) in (int, float)) for f in (fa, fb))
def _zone_objects(zone): return ZoneConfig(**{**zone, 'zones': [Zone(**item) for item in zone['zones']]})
def _plain_zone(zone):
    if set(zone) != {'zones', 'tpms_type', 'k_s'} or not isinstance(zone['zones'], list): return False
    req, opt = {'name', 'y_frac_start', 'y_frac_end', 'L_mm', 't_mm'}, {'props_A', 'props_B'}
    return all(isinstance(row, dict) and req <= row.keys() <= req | opt for row in zone['zones'])

def saved_inputs(case, shape, *, port_windows_fit, checked_geometry=False, packing=nullcontext):
    cfg = dict(case.parameters)
    if not checked_geometry: validate_thermal_geometry(cfg['thermal_geometry'], shape)
    if set(cfg['flow_inputs']) != {'A', 'B'}: raise ValueError('prepared flow inputs require both physical sides')
    settings = _legacy_zone_units(mutable_data(cfg['run_settings']))
    if cfg['z_axis'] == 'continuous':
        settings['zones'] = dict(enabled=True, axis='continuous', config=mutable_data(cfg['continuous_field']))
    packed, experiment_spec = _can_pack_settings(settings), None
    if packed:
        values = cfg['compute_cfg'] = _checked_saved_2d_settings(settings, port_windows_fit=port_windows_fit)
        if values['df_mode'] == 'experimental': experiment_spec = values
    else:
        cfg['compute_cfg'] = vars(ComputeConfig.from_dict(settings, prepared_grid=True))
        if cfg['compute_cfg']['df_mode'] == 'experimental':
            raise ValueError('saved experimental 2D settings lack the fields that the experiment check requires; '
                             'prepare the original configuration again')
    with packing(experiment_spec):
        cfg['Lcell'], cfg['t_wall'] = reject_boolean(cfg['L_cell_m']) * 1e3, reject_boolean(cfg['t_wall_m']) * 1e3
        design = case.design_fields
        if case.metadata['design_mode'] == 'uniform':
            cfg['za'], props = None, cfg['static_properties']
            solid = np.asarray(reject_boolean(design['K_ss_arr']))
            if solid.shape != shape: raise ValueError('prepared design field K_ss_arr does not match the physical grid')
            cfg['static_properties'] = {**props, 'geometry': {**props['geometry'], 'K_ss': float(solid[0, 0])}}
        else:
            for name in ('L_field', 't_field'):
                if np.shape(design.get(name + '_m')) != shape:
                    raise ValueError(f'prepared zoned 2D case requires a positive {name}; prepare the original configuration again')
            if cfg['thermal_geometry']['fields'] is None:
                raise ValueError('prepared zoned 2D case requires per-cell thermal geometry; prepare the original configuration again')
            cfg['za'] = dict(design)
            if 'grid_cells' in design: cfg['za'].update(_legacy_zone_units({'grid_cells': mutable_data(design['grid_cells'])}))
        zone = _legacy_zone_units(mutable_data(cfg['zone_config']))
        if isinstance(zone, dict) and (not packed or not _plain_zone(zone)): zone = _zone_objects(zone)
        cfg['zone_config'] = zone
        return cfg, dict(energy_dx=case.grid['dx'], energy_dy=case.grid['dy']), experiment_spec

def zone_result(cfg, prepared, temperature, *, solver_library=None):
    axis, design = cfg['z_axis'], cfg['za']
    if cfg['zone_config'] is None or design is None: return None
    if axis == 'continuous': return dict(axis_dir=axis, boundaries=[], boundaries_x=[], boundaries_y=[], stats=[])
    if axis == 'grid':
        zones = [(f'g{i}', c['L'], c['t']) for i, c in enumerate(design.get('grid_cells', ()))]
        fractions = design.get('x_bounds', ()), design.get('y_bounds', ())
    else:
        config = cfg['zone_config']
        is_map = isinstance(config, Mapping)
        defs, get = (config['zones'] if is_map else config.zones), ((lambda r, k: r[k]) if is_map else getattr)
        zones = [(get(r, 'name'), get(r, 'L_mm'), get(r, 't_mm')) for r in defs]
        ends = [get(r, 'y_frac_end') for r in defs[:-1]]
        fractions = ((), ends) if axis == 'y' else (ends, ())
    stats, x, y = full_2d_stage.zone_temperatures(
        (prepared['energy_dx'], prepared['energy_dy']), temperature,
        design['zone_id'], zones, (cfg['L'], cfg['H']), fractions, solver_library=solver_library)
    from tm1.run_control.logutil import log_zone_report
    log_zone_report(stats)
    if axis == 'grid': return dict(axis_dir=axis, boundaries=[], boundaries_x=x, boundaries_y=y, stats=stats)
    return dict(axis_dir=axis, boundaries=y if axis == 'y' else x, boundaries_x=None, boundaries_y=None, stats=stats)
def _model_balance(thermal, result, outer_index, *, fine=False):
    if thermal['mode'] != 'model_h': return None
    balance = deepcopy(thermal['model_h'])
    balance.pop('energy_finishing_checks', None)
    balance.update(
        mass_source=('conservative coarse-face prolongation; no fine SIMPLE' if fine
                     else 'last thermal input: actual signed SIMPLE faces'),
        outer_index=outer_index, outer_converged=bool(result['outer_converged']),
        post_after_last_thermal=bool(result['post_after_last_thermal']),
        **({'state': 'raw refined thermal return'} if fine else {'raw_state_matches_last_thermal': True}))
    return balance
def _fine_evidence(fine, balance):
    if fine is None: return {}
    ev = dict(zip(('Ta', 'Tb', 'Ts'), fine['temperature']), dx=fine['dx'], dy=fine['dy'],
              eps=fine['epsilon'], model_h_balance=balance, energy=fine.get('physical_ledger'),
              **{p + lbl: fine[k][i] for i, lbl in enumerate('AB')
                 for p, k in (('uc', 'uc'), ('vc', 'vc'), ('rho_cp_', 'rho_cp'),
                              ('inlet_', 'inlet_profile'), ('outlet_', 'outlet_profile'))})
    if 'native_metadata' in fine: ev['native'] = fine['native_metadata']
    if 'temperature_evidence' in fine:
        ev.update(temperature=fine['temperature_evidence'], mass_unit='kg/(s m)',
                  **{'mass_' + lbl: (fine['mass_x'][i], fine['mass_y'][i]) for i, lbl in enumerate('AB')})
    return ev

def capture_result(case, cfg, prepared, native, *, application_hv, zone_summary, stage_fields, solver_library=None):
    if native['cancelled']: raise CancelledError('compute cancelled by user')
    settings, main, fine, sc = cfg['compute_cfg'], native['main'], native['fine'], native['capture_scalars']
    mode, outer_index = main['mode'], native['outer_index']
    model_balance = _model_balance(main, native, outer_index)
    fine_balance = None if fine is None else _model_balance(fine, native, outer_index, fine=True)
    fine_info = None if fine is None else dict(
        converged=fine['stop'] == 0, iterations=fine['iterations'], residual=fine['residual'],
        extrapolated=bool(native['fine_extrapolated']),
        **({} if fine_balance is None else dict(model_h_balance=fine_balance,
           energy_finishing_checks=deepcopy(fine['model_h']['energy_finishing_checks']))))
    true_h_info = main['true_h'] if mode in ('true_h', 'conservative_energy') else None
    true_balance = None if true_h_info is None else dict(
        Q_A=native['duty'][0], Q_B=native['duty'][1], units='W/m', outer_index=outer_index,
        converged=bool(native['thermal_ok']), iterations=main['iterations'], residual=main['residual'],
        pressure_source='air: P_ref_abs + SIMPLE gauge; frozen fluids: P_in + SIMPLE gauge - open-area physical inlet-face gauge',
        P_in_A_Pa=settings['fluid_A'].P_in_Pa, P_in_B_Pa=settings['fluid_B'].P_in_Pa,
        outer_converged=bool(native['outer_converged']), post_after_last_thermal=bool(native['post_after_last_thermal']),
        state='last true-h solve, before any final post update',
        **{f'P_{lbl}_range_Pa': list(sc['pressure_ranges'][i]) for i, lbl in enumerate('AB')},
        **{k: deepcopy(true_h_info[k]) for k in _TRUE_H_KEYS if k in true_h_info})
    records = closure_diagnostics('full_2d', native['range_warnings'], native['sco2_notices'], '2D main-hv')
    warnings = list(cfg['warnings_list'])
    merge_warnings(current_warnings(), [native['range_warnings']])
    warnings.extend(warning_messages(native['range_warnings']))
    notices = {}
    with warning_scope(notices): replay_sco2_notices(native['sco2_notices'], '2D main-hv')
    merge_warnings(current_warnings(), [notices])
    warnings.extend(warning_messages(notices))
    records.extend(native['solver_notices'])
    warnings.extend(row['message'] for row in native['solver_notices'])
    pressure_states, pressure_evidence = {}, {}
    ev = dict(zip(('Ta', 'Tb', 'Ts'), main['temperature']),
              fine=_fine_evidence(fine, fine_balance),
              true_h=None if true_h_info is None else true_h_info['_native_state'],
              model_h_balance=model_balance, mode=mode, split_A=cfg['thermal_geometry']['split_A'],
              outer_index=outer_index, final_after_thermal=bool(native['post_after_last_thermal']),
              K_ss=main['solid_conductivity'], input_resolution=cfg['_input_resolution'],
              property_sampling=native['property_sampling'], physical_ledger=main.get('physical_ledger'),
              **({'temperature': main['temperature_evidence']} if 'temperature_evidence' in main else {}))
    for i, lbl in enumerate('AB'):
        flow, op = native['flow'][i], cfg['boundary_openings'][lbl]
        pressure_states[lbl] = flow['inlet_pressure']
        pressure_evidence[lbl] = dict(inlet_gauge_Pa=flow['pressure'][:, 0], outlet_gauge_Pa=flow['pressure'][:, -1],
            inlet_fraction=op['in_profile_frac'], outlet_fraction=op['out_profile_frac'],
            outlet_geom_frac=op['out_geom_frac'], reference_abs_Pa=flow['reference_pressure'])
        ev.update({'P_thermal_' + lbl: main['pressure'][i], 'P_report_' + lbl: flow['absolute_pressure'],
                   'h_v' + lbl: main['hv'][i], 'mass_flux_' + lbl: native['thermal_mass'][i],
                   'rho_cp_' + lbl: None if mode in ('true_h', 'conservative_energy') else main['rho_cp'][i]})
    ev['pressure'] = pressure_evidence
    gates = native['convergence_gates']
    detail = dict(
        inlet_pressure=pressure_states, outer_converged=gates['outer_converged'], outer_iters=int(native['iterations']),
        outer_hit_cap=not gates['outer_converged'], simple_ok=gates['simple_ok'], ltne_ok=gates['ltne_ok'],
        richardson_ok=gates['richardson_ok'], ltne_iterations=int(main['iterations']), ltne_residual=float(main['residual']),
        enthalpy_balance_ok=bool(native['pair_balance_ok']),
        model_h_balance_ok=bool(native['model_balance_ok']) if mode == 'model_h' else None, envelope_ok=gates['envelope_ok'])
    diags = dict(
        sco2_nu_observations=native['sco2_nu_observations'],
        T_out_A_K=native['outlet_temperature'][0], T_out_B_K=native['outlet_temperature'][1],
        dP_A=native['pressure_drop'][0], dP_B=native['pressure_drop'][1], Q_total=native['q_total'],
        mass_flow_A_kg_s_per_m=native['inlet_mass'][0], mass_flow_B_kg_s_per_m=native['inlet_mass'][1],
        warnings_list=warnings, solver_converged=bool(native['converged']), convergence_detail=detail,
        Q_A=native['duty'][0], Q_B=native['duty'][1], Q_net=sc['q_net'], energy_imbalance_rel=native['energy_imbalance'],
        Q_enthalpy_A=sc['absolute_duty'][0], Q_enthalpy_B=sc['absolute_duty'][1],
        Q_solid_richardson=native['q_solid'], Q_richardson_warn=bool(native['fine_warning']), richardson_info=fine_info,
        model_h_balance=None if model_balance is None else dict(main=model_balance, fine=fine_balance),
        true_h_balance=true_balance, envelope_valid=bool(native['envelope_ok']),
        envelope_reasons=[f'[{lbl}] {r}' for lbl, fl in zip('AB', native['flow']) for r in fl['envelope_reasons']],
        p_clip_hits=sc['pressure_clip_hits'],
        df_metadata=dict(mode=settings['df_mode'], **{lbl: cfg['flow_inputs'][lbl]['metadata'] for lbl in 'AB'}),
        native_full_2d=dict(numerical_driver='cpp', range_observations=native['range_observations']))
    if native['main']['true_h'] is not None:
        diags['native_full_2d'].update(entry_version=native['entry_version'],
            energy_history=[dict(iteration=r['iteration'], **r['energy_info']) for r in native['outer_history']])
    for i, lbl in enumerate('AB'):
        st, fl = pressure_states[lbl], native['flow'][i]
        diags.update({'P_in_realized_' + lbl: np.nan if st is None else st['realized_Pa'],
                      'P_in_shoot_resid_' + lbl: np.nan if st is None else st['relative_error'],
                      'residuals_' + lbl: list(fl['history']['legacy']),
                      'mass_imbalance_rel_' + lbl: fl['result']['mass']['global_residual']})
    props = cfg['static_properties']
    r_a, r_b = props['A'], props['B']
    application = dict(
        coeffs=dict(K_ffA=r_a['K_ff'], K_ffB=r_b['K_ff'], K_ss=props['geometry']['K_ss'], h_vA=application_hv[0], h_vB=application_hv[1]),
        props=dict(rho_A=r_a['rho'], rho_B=r_b['rho'], mu_A=r_a['mu'], mu_B=r_b['mu']), zones=zone_summary)
    audit = {
        **{k: native[k] for k in ('continuation', 'runtime_resources', '_native_applicability', 'effective_settings',
                                  'enthalpy_update_normalization', 'simple_velocity_relaxation', 'simple_flow',
                                  'model_h_iterations') if k in native},
        **({'native': native['native_metadata']} if 'native_metadata' in native else {}),
        'diagnostic_records': tuple(records), '_last_closure_ranges': native['last_closure_ranges'],
    }
    return _capture_result(case, stage_fields, ev, application, diags, audit=audit, solver_library=solver_library,
                           facts=native['execution_facts'], backend_version=f"full_2d_v{native['entry_version']}")

def _capture_result(case, stage_fields, native, application, diags, *, audit, facts, backend_version, solver_library=None):
    fields, field_metadata = stage_fields
    ledger = native.get('physical_ledger')
    if ledger is not None and ledger['physical_boundary_complete'] is None:
        p = case.parameters
        ledger = dict(ledger, physical_boundary_complete=all(
            ports_complete(native['mass_flux_' + s], p['dir_' + s], p['boundary_openings'][s]['in_geom_frac'],
                           p['boundary_openings'][s]['out_geom_frac'], solver_library=solver_library) for s in 'AB'))
    model_metadata = dict(case.metadata['model_metadata'],
                          **({k: native['true_h'][k] for k in ('enthalpy_eos', 'sco2_enthalpy_eos')
                              if native['true_h'] and k in native['true_h']}))
    metadata = dict(
        **audit, dimension=2, quantity_basis='per_unit_depth', thermal_mode=native['mode'], split_A=native['split_A'],
        **({'temperature_transport': native['temperature']['definition']} if 'temperature' in native else {}),
        rho_cp_A=native['rho_cp_A'], rho_cp_B=native['rho_cp_B'], parameters=case.parameters,
        design_fields=case.design_fields, design_mode=case.metadata['design_mode'], application=application,
        model_metadata=model_metadata, notices=case.metadata['notices'], diagnostics=diags,
        df_metadata=diags['df_metadata'], model_roles=case.metadata['model_roles'],
        **{k: native[k] for k in ('input_resolution', 'property_sampling') if k in native},
        reporting_reference={k: diags[k] for k in ('Q_total', 'dP_A', 'dP_B', 'T_out_A_K', 'T_out_B_K')})
    metadata['execution_record'] = execution_record('cpp', backend_version, metadata, roles=case.metadata['model_roles'], **facts)
    return FieldResult(
        result_id=str(uuid4()), case_id=case.case_id, backend_id='cpp', backend_version=backend_version,
        grid=case.grid, fields=fields, field_metadata=field_metadata, model_refs=case.model_refs,
        boundary_fluxes=dict(
            energy=ledger, mass_A=native['mass_flux_A'], mass_B=native['mass_flux_B'], mass_unit='kg/(s m)',
            mass_axes=('x-face', 'y-face'), mass_sign='positive along physical coordinate axis',
            state='last main thermal input', model_h=native['model_h_balance'], true_h=native['true_h'], fine=native['fine'],
            **({'temperature': native['temperature']} if 'temperature' in native else {})),
        pressure_evidence=native['pressure'],
        run_status=dict(execution='completed', converged=bool(diags['solver_converged']),
                        envelope_valid=bool(diags['envelope_valid']),
                        final_flow_after_last_thermal=native['final_after_thermal'], outer_index=native['outer_index']),
        metadata=metadata)

def run_case(case, control=RunControl(), *, resume_state=None, checkpoint=None, checkpoint_due=None):
    if control.backend != 'cpp' or control.native_library is None:
        raise ValueError('full native 2D requires backend=cpp and an explicit native_library')
    control.check_cancelled()
    try:
        driver = full_2d_stage.StageDriver(control.native_library, table_directory=control.native_table_directory)
    except Exception:
        execution_grid(case); raise
    checked = driver.mesh_shape(case)
    cfg, prepared, experiment_spec = saved_inputs(
        case, execution_grid(case, checked), checked_geometry=checked is not None,
        packing=driver.packing, port_windows_fit=driver.module.plane_port_windows_fit)
    native, stage_fields, report, application_hv = full_2d_stage.run_stage(
        driver, case, cfg, prepared, control, experiment_spec,
        resume_state=resume_state, checkpoint=checkpoint, checkpoint_due=checkpoint_due)
    cfg['_input_resolution'] = resolved_input_record(case, **report['input'])
    native['execution_facts'] = link_execution(report, case, native['main']['true_h'])
    zone_summary = (None if cfg['zone_config'] is None or cfg['za'] is None else
                    zone_result(cfg, prepared, native['main']['temperature'],
                                solver_library=None if cfg['z_axis'] == 'continuous' else driver.module))
    result = capture_result(case, cfg, prepared, native, application_hv=application_hv,
                            zone_summary=zone_summary, stage_fields=stage_fields, solver_library=driver.module)
    control.report_progress(100)
    return result
