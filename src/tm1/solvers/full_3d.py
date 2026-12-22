from collections.abc import Mapping
from uuid import uuid4
import numpy as np
from tm1.cpp_interface import full_3d_stage
from tm1.data_types.case_data import resolved_input_record
from tm1.data_types.compute_config import Sco2NuConfig, reject_removed_grid_options, reject_retired_research_options
from tm1.data_types.field_result import FieldResult, execution_record
from tm1.data_types.model_refs import freeze_value
from tm1.data_types.persistence_validation import (
    grid_axes, validate_axis_permutation, validate_case_air_pressures,
    validate_forchheimer_scale_field, validate_grid, validate_thermal_geometry,
)
from tm1.run_control.run_warnings import current_warnings, merge_warnings, replay_sco2_notices
from .stage_execution import closure_diagnostics, link_execution, stage_notice

_KRYLOV_KEYS = ('total_krylov_steps', 'max_step_krylov_steps', 'factorizations', 'max_step_true_residual', 'linear_steps')
_TRUE_H_KEYS = ('exit_reason', 'enthalpy_clip_counts', 'effective_settings', 'coupled_energy_balance',
                'equation_energy_balance', 'energy_algorithm', 'energy_algorithm_version', 'temperature_update_K')
_SIMPLE_KEYS = ('exit_reason', 'final_res', 'res_norm_ref', 'final_res_mom',
                'final_res_mass_local', 'final_res_mass_global', 'outlet_backflow_frac')
_SOLVER_MESSAGES = {
    'solver.simple_final': 'SIMPLE momentum solve did not converge in the FINAL solve: {solves}'
        ' — the reported velocity/pressure field is not converged (inspect the F2 residuals and iteration budget).',
    'solver.simple_transient': 'SIMPLE momentum solve stalled in a TRANSIENT (superseded) solve: {solves}'
        ' — the cold-start field was re-solved by the outer loop and the '
        'reported field DID converge, so this is informational. It does flag a hard cold start (typically high u).',
    'solver.nonfinite_field': 'Non-finite (NaN/inf) cells in the converged temperature or '
        'velocity field — the result is not physical; solver_converged is forced False.',
}

def run_case(case, control, *, resume_state=None, checkpoint=None, checkpoint_due=None):
    if control.backend != 'cpp': raise ValueError('full native 3D requires backend=cpp')
    if not control.native_library: raise ValueError('cpp requires RunControl.native_library for this host')
    control.check_cancelled()
    try:
        driver = full_3d_stage.StageDriver(control.native_library, table_directory=getattr(control, 'native_table_directory', None))
    except Exception:
        validate_saved_axes(case); raise
    if (checked := driver.mesh_shape(case)) is None: validate_saved_axes(case)
    shape, cell_mm, wall_mm, nu = validate_saved_case(case, checked)
    output = full_3d_stage.run_stage(driver, case, shape, cell_mm, wall_mm, nu, control,
                                     resume_state=resume_state, checkpoint=checkpoint, checkpoint_due=checkpoint_due)
    cfg, detached, report = case.parameters, output['detached'], output['report']
    eff = dict(report['effective_settings'])
    if (study_exec := _study_execution_identity(cfg)) is not None: eff['study_execution'] = study_exec
    detached.update(
        {k: report[k] for k in ('property_sampling', 'enthalpy_update_normalization', 'model_h_iterations', 'solver_warnings')},
        effective_settings=eff, _input_resolution=resolved_input_record(case, **report['input']),
        last_closure_ranges=output['last_closure_ranges'],
        stage_diagnostics=diagnostics(output['raw_diagnostics'], cfg, case.design_fields),
        execution_facts=link_execution(report, case, detached['true_h']),
        _native_applicability=output['native_applicability'], capture_scalars=output['summary'],
        bootstrap_trace=output['bootstrap'],
        diagnostic_records=closure_diagnostics('full_3d', output['closure_warnings'], output['sco2_notices'], '3D h_v property refresh'),
        **{k: output[k] for k in ('temperature_evidence', 'native_metadata', 'physical_ledger') if k in output})
    add_run_evidence(detached, output['resolved'], output['entry_version'], control, output['cpu_threads'], resume_state)
    merge_warnings(current_warnings(), [output['closure_warnings']])
    replay_sco2_notices(output['sco2_notices'], '3D h_v property refresh')
    control.check_cancelled()
    return capture_result(case, cfg, cfg['prepared'], detached, 2)
def validate_saved_axes(case):
    grid_axes(case.grid)
    for side, axes in case.parameters['prepared']['axes'].items():
        if axes is not None: validate_axis_permutation(axes, side)

def validate_saved_case(case, checked_shape=None):
    if case.grid.get('dimension') != 3: raise ValueError('3D execution requires a prepared 3D grid')
    validate_case_air_pressures(case)
    cfg = case.parameters
    reject_retired_research_options(cfg)
    reject_removed_grid_options(cfg, prefix='parameters.')
    if missing := {'thermal_geometry', 'df_application'} - cfg.keys():
        raise ValueError(f'incomplete prepared 3D execution data: {sorted(missing)}')
    shape = checked_shape
    if shape is None:
        shape = validate_grid(case.grid)
        validate_thermal_geometry(cfg['thermal_geometry'], shape)
    prepared, active = cfg['prepared'], case.metadata.get('active_fluids')
    if active is not None and (tuple(prepared['axes']) != tuple(active) or set(prepared['openings']) != set(active)
            or tuple(s for s in 'AB' if cfg['fluid_' + s + '_cfg'] is not None) != tuple(active)):
        raise ValueError('prepared active fluids disagree with the ports and axis maps')
    for axis, count in zip('xyz', shape):
        if prepared['N' + axis] != count: raise ValueError(f'prepared {axis} count and grid disagree')
    for side in 'AB':
        if (axis := prepared['axes'].get(side)) is not None:
            for mask in prepared['openings'][side].values():
                if np.shape(mask) != (axis['N_cross1'], axis['N_cross2']):
                    raise ValueError(f'invalid prepared fluid {side} opening mask')
    nu = Sco2NuConfig(**cfg['sco2_nu'])
    validate_forchheimer_scale_field(case, shape)
    known = {'eps_arr', 'eps_A', 'eps_B', 'K_m2', 'cF_per_m', 'K_ss', 'L_field_m', 't_field_m', 'forchheimer_scale_A'}
    for name, field in case.design_fields.items():
        arr = np.asarray(field)
        if arr.ndim and arr.shape != shape: raise ValueError(f'prepared design field {name} does not match the grid')
        if name not in known:
            if not np.all(np.isfinite(arr) & (arr > 0)): raise ValueError(f'prepared design field {name} must be finite and positive')
            if name.startswith('eps') and not np.all(arr < 1): raise ValueError(f'prepared porosity {name} must be below one')
    return shape, cfg['L_cell_m'] / 1e-3, cfg['t_wall_m'] / 1e-3, nu
def _study_execution_identity(cfg):
    mode = next((m for k, m in (('graded_lt_sensitivity_study', 'graded_lt_sensitivity'), ('graded_l_study', 'graded_l'),
                                ('graded_t_study', 'graded_t'), ('per_cell_hx_transfer', 'graded_t')) if cfg.get(k)), None)
    if mode is None: return None
    identity = dict(study_mode=mode, per_cell_hx_transfer=bool(cfg.get('per_cell_hx_transfer', False)),
                    df_mode=str(cfg.get('df_mode', 'cfd_smooth')))
    if mode == 'graded_l' and not identity['per_cell_hx_transfer'] and identity['df_mode'] == 'cfd_smooth':
        app_a = (cfg.get('df_application') or {}).get('A')
        if isinstance(app_a, Mapping) and app_a.get('sensitivity_variant') == 'scalar_sf_const_air':
            identity['sensitivity_variant'] = 'scalar_sf_const_air'
    return identity

def diagnostics(raw, config, design):
    drag = lambda v: v['minimum'] if v['scalar'] else dict(min=v['minimum'], max=v['maximum'])
    mode = config.get('df_mode', 'cfd_smooth')
    base_k, base_cf = [v['minimum'] if np.size(design[n]) == 1 else drag(v) for n, v in zip(('K_m2', 'cF_per_m'), raw['base_drag'])]
    summary, ratios = dict(mode=mode), {}
    app_map = config.get('df_application') if isinstance(config.get('df_application'), Mapping) else {}
    app_a = app_map.get('A')
    scalar_sf_variant = (mode == 'cfd_smooth' and config.get('graded_l_study') is True
                         and not config.get('per_cell_hx_transfer', False)
                         and isinstance(app_a, Mapping) and app_a.get('sensitivity_variant') == 'scalar_sf_const_air')
    for i, side in enumerate('AB'):
        for off, sfx in enumerate(('', '_cellmax')): ratios['eps_' + side + '_strict' + sfx] = raw['strict_ratios'][2 * i + off]
        summary[side] = None
        if not raw['executed_sides'][i]: continue
        applied_k, applied_cf = [drag(v) for v in raw['applied_drag'][i]]
        if mode == 'experimental': row = dict(app_map.get(side, {}))
        elif scalar_sf_variant:
            app_side = app_map.get(side) or {}
            row = dict(scale_K=float(app_side.get('scale_K', 1.)), scale_F=float(app_side.get('scale_F', 1.)),
                       scale_F_mode='scalar', campaign=raw['cfd_campaign'], scope=raw['cfd_scope'],
                       **({'sensitivity_variant': 'scalar_sf_const_air'} if side == 'A' else {}))
        else: row = dict(scale_K=1., scale_F=1., campaign=raw['cfd_campaign'], scope=raw['cfd_scope'])
        summary[side] = dict(row, base_K=base_k, base_cF=base_cf, applied_K=applied_k, applied_cF=applied_cf)
    return dict(df_metadata=summary, strict_ratios=ratios, history_converged=raw['history_converged'],
                transient=raw['transient'], final=raw['final'])
def add_run_evidence(detached, resolved, entry_version, control, cpu_thread_limit, resume_state):
    if resume_state is not None:
        detached['continuation'] = dict(format='full_3d_continuation_v1', build=resume_state['build'],
            completed_outer_steps=int(resume_state['state.result.outer.size'][0]), saved_phase=int(resume_state['state.phase'][0]))
    detached.update(simple_velocity_relaxation=resolved['simple_velocity_relaxation'], max_outer=resolved['max_outer'],
                    thermal_iterations=resolved['thermal_iterations'], entry_version=entry_version)
    budgets = {row['outer_index']: row['settings']['total_iteration_budget'] for row in detached['model_h_iterations']['records']}
    for row in detached['outer']:
        if 'coupling_startup' in row: row['coupling_startup']['iteration_budget'] = budgets[row['outer']]
    if cpu_thread_limit is not None:
        detached['runtime_resources'] = dict(cpu_thread_limit=cpu_thread_limit,
            requested_cpu_threads=control.cpu_threads, policy='native_cpu_limit_v1')

def capture_result(case, cfg, p, r, abi):
    scalars, (fields, field_metadata) = r['capture_scalars'], r['stage_fields']
    pressure, report = {}, {}
    for s, lbl in enumerate('AB'):
        if (f := r['flow'][s]) is None: continue
        pressure[lbl] = dict(P=f['pressure'], dx=f['widths'][0], dy=f['widths'][1], dz=f['widths'][2],
            inlet_frac=f['inlet_opening'], outlet_frac=f['outlet_opening'], P_ref_abs=f['pressure_reference'],
            axis_map=case.parameters['prepared']['axes'][lbl], unit='Pa', axes=('solver_x', 'solver_y', 'solver_z'),
            stream_axis=1, state='final SIMPLE flow', method='face_extrapolation_v1')
        report[lbl] = dict(direction=cfg['fluid_' + lbl + '_cfg']['dir'])
    captured = r['stage_diagnostics']
    df_metadata, strict = captured['df_metadata'], captured['strict_ratios']
    model_h_calls = r['model_h_iterations']['records']
    thermal_budget = model_h_calls[-1]['settings']['total_iteration_budget'] if model_h_calls else r['thermal_iterations']
    coupled_calls, coupled_by_outer = {}, {}
    for call in model_h_calls:
        if 'linear_steps' in call:
            coupled_calls[(call['outer_index'], call['attempt'])] = call
            coupled_by_outer.setdefault(call['outer_index'], []).append(call)
    ltne = []
    for h in r['outer']:
        row = {k: h[k] for k in ('outer', 'iters', 'converged', 'residual', 'coupling_startup',
                                 'energy_finishing_checks', 'model_h_balance') if k in h}
        if 'coupling_startup' in row and 'rejected_attempts' in row['coupling_startup']:
            row['coupling_startup'] = {**row['coupling_startup'], 'rejected_attempts': [
                {**att, **({k: c[k] for k in _KRYLOV_KEYS} if (c := coupled_calls.get((h['outer'], i))) is not None else {})}
                for i, att in enumerate(row['coupling_startup']['rejected_attempts'])]}
        if outer_calls := coupled_by_outer.get(h['outer']): row.update({k: outer_calls[-1][k] for k in _KRYLOV_KEYS})
        if 'true_h_info' in h:
            info = h['true_h_info']
            row['true_h_balance'] = dict(
                Q_A=info['Q_A'], Q_B=info['Q_B'], units='W', outer_index=h['outer'], converged=h['converged'],
                iterations=h['iters'], residual=h['residual'], pressure_source='completed SIMPLE P_ref_abs + gauge',
                P_in_A_Pa=cfg['P_inA'], P_in_B_Pa=cfg['P_inB'],
                P_A_offset_Pa=h['pressure_reference'][0], P_B_offset_Pa=h['pressure_reference'][1],
                P_A_range_Pa=h['pressure_range'][0], P_B_range_Pa=h['pressure_range'][1],
                **{k: info[k] for k in _TRUE_H_KEYS if k in info})
        ltne.append(row)
    final_info, has_b = ltne[-1], bool(r['flow'][1])
    pressure_states = {lbl: None if f is None else f['inlet_pressure'] for lbl, f in zip('AB', r['flow'])}
    simple_detail = lambda f: None if f is None else dict(
        **{k: f['last'][k] for k in _SIMPLE_KEYS}, convergence_mode='f2', iterations=len(f['legacy']))
    diags = dict(
        dP=r['pressure_drop'][0], dP_A=r['pressure_drop'][0], dP_B=r['pressure_drop'][1],
        Lx=cfg['L'], Ly=cfg['H'], Lz=cfg['Lz'], Q=r['duty'][0], Q_total=r['duty'][0],
        Q_enthalpy_A=r['duty'][0], Q_enthalpy_B=r['duty'][1], Q_solid_B=r['solid_exchange'][1],
        mass_flow_A_kg_s=r['inlet_mass'][0], mass_flow_B_kg_s=r['inlet_mass'][1] if has_b else None,
        u_A=cfg['u_A'], T_in=cfg['T_inA'],
        T_A_out=r['outlet_temperature'][0], T_B_out=r['outlet_temperature'][1] if has_b else None,
        T_out_A=r['outlet_temperature'][0], T_out_B=r['outlet_temperature'][1] if has_b else None,
        dir_A=cfg['fluid_A_cfg']['dir'], dir_B=cfg['fluid_B_cfg']['dir'] if has_b else None,
        Q_sA=r['solid_exchange'][0], Q_sB=r['solid_exchange'][1], Q_net=scalars['q_net'],
        energy_imbalance_rel=r['energy_imbalance'],
        mass_imbalance_rel_A=r['mass_imbalance'][0], mass_imbalance_rel_B=r['mass_imbalance'][1],
        Q_AB_imbalance_rel=r['enthalpy_imbalance'],
        Q_sA_interior=r['interior_exchange'][0], Q_sB_interior=r['interior_exchange'][1],
        Q_interior=r['interior_duty'], AB_interior=r['interior_imbalance'], **strict,
        _ltne_info=ltne, _max_outer=r['max_outer'], _ltne_max_iter=thermal_budget,
        _needs_full_validate=bool(p.get('compact', False) and not captured['history_converged']),
        sco2_nu_observations=r['nu_observations'], df_metadata=df_metadata,
        solver_converged=r['converged'], envelope_valid=r['envelope_ok'],
        envelope_reasons=r['envelope_reasons'], envelope_warnings=list(r['warnings']),
        p_clip_hits=scalars['pressure_clip_hits'], coarse_bootstrap_trace=r['bootstrap_trace'],
        **{f'P_in_realized_{lbl}': np.nan if st is None else st['realized_Pa'] for lbl, st in pressure_states.items()},
        **{f'P_in_shoot_resid_{lbl}': np.nan if st is None else st['relative_error'] for lbl, st in pressure_states.items()},
        convergence_detail=dict(
            inlet_pressure=pressure_states, simple_A=simple_detail(r['flow'][0]), simple_B=simple_detail(r['flow'][1]),
            simple_nonconv=r['simple_failures'], outer_dT=[h['temperature_change'] for h in r['outer']],
            outer_converged=r['outer_ok'], outer_iters=len(r['outer']), outer_hit_cap=not r['outer_ok'],
            simple_ok=r['simple_ok'], simple_nonconv_final=captured['final'], simple_nonconv_transient=captured['transient'],
            simple_exit_A=r['flow'][0]['last']['exit_reason'],
            simple_exit_B=None if not has_b else r['flow'][1]['last']['exit_reason'],
            ltne_ok=r['thermal_ok'], fields_finite=r['finite_fields'], envelope_ok=r['envelope_ok']),
        native_full_3d=dict(
            abi=abi, entry_version=r['entry_version'], numerical_driver='cpp',
            coarse_bootstrap={lbl: None if f is None else f['bootstrap'] for lbl, f in zip('AB', r['flow'])},
            pressure={lbl: None if f is None else f['last']['pressure'] for lbl, f in zip('AB', r['flow'])}),
        **{f'{m}_balance': dict(final_info[f'{m}_balance'], outer_converged=r['outer_ok'],
            post_after_last_thermal=r['post_after_last_thermal'],
            state='last true-h solve, before any final post update' if m == 'true_h'
                  else 'last model-h thermal solve, before any final post update') if f'{m}_balance' in final_info else None
           for m in ('true_h', 'model_h')})
    records = r['diagnostic_records']
    for w in r['solver_warnings']:
        msg = _SOLVER_MESSAGES[w['code']].format(solves=', '.join(w.get('solves', ())))
        diags['envelope_warnings'].append(msg)
        records.append(stage_notice(message=msg, route='full_3d', **w))
    diags['envelope_warnings'] = list(dict.fromkeys(diags['envelope_warnings']))
    model_metadata, mass = dict(case.metadata['model_metadata']), freeze_value(r['mass'])
    true_h = None if r['true_h'] is None else dict(r['true_h']['_native_state'], mass_flux_A=mass[0], mass_flux_B=mass[1])
    if true_h and 'enthalpy_eos' in true_h: model_metadata['enthalpy_eos'] = true_h['enthalpy_eos']
    emit_audit = bool(cfg.get('_emit_audit', False))
    if emit_audit:
        for s, lbl in enumerate('AB'):
            f, bc = r['flow'][s], cfg['fluid_' + lbl + '_cfg']
            diags['_audit_s' + lbl + '_face'] = None if f is None else dict(
                u=f['u'], v=f['v'], w=f['w'], rho=f['density'], outlet_coeff=scalars['audit_outlet'][s],
                inlet_frac=f['inlet_opening'], outlet_frac=f['outlet_opening'], eps=f['epsilon'],
                dx=f['widths'][0], dy=f['widths'][1], dz=f['widths'][2],
                dir_real=bc['dir'], solver_to_real_perm=p['axes'][lbl]['solver_to_real_perm'])
            for k, val in (('m_dot_' + lbl + '_simple', r['inlet_mass'][s]), ('cp_' + lbl, r['inlet_cp'][s]),
                           ('T_in' + lbl, cfg['T_in' + lbl]), ('u_' + lbl, cfg['u_' + lbl]), ('f' + lbl, bc)):
                diags['_audit_' + k] = val if f is not None else None
            diags['_audit_P_in' + lbl] = cfg['P_in' + lbl]
        diags.update(_audit_eps=float(cfg['eps']), _audit_m_dot_B_phys_in=r['physical_mass_in'][1] if has_b else None,
                     _audit_m_dot_B_phys_out=r['physical_mass_out'][1] if has_b else None)
    backend_version = f"full_3d_v{r['entry_version']}"
    metadata = dict(
        **{k: r[k] for k in ('continuation', 'runtime_resources') if k in r},
        **({'native': r['native_metadata']} if 'native_metadata' in r else {}),
        **({'temperature_transport': r['temperature_evidence']['definition']} if 'temperature_evidence' in r else {}),
        _last_closure_ranges=r['last_closure_ranges'], dimension=3, quantity_basis='total', thermal_mode=r['mode'],
        parameters=case.parameters, design_fields=case.design_fields, input_resolution=r['_input_resolution'],
        property_sampling=r['property_sampling'], enthalpy_update_normalization=r['enthalpy_update_normalization'],
        simple_velocity_relaxation=r['simple_velocity_relaxation'], model_h_iterations=r['model_h_iterations'],
        diagnostic_records=tuple(records), effective_settings=r['effective_settings'],
        design_mode=case.metadata['design_mode'], model_metadata=model_metadata, notices=case.metadata['notices'],
        application=dict(
            coeffs=dict(K_ffA=r['final_conductivity'][0], K_ffB=r['final_conductivity'][1], K_ss=fields['K_ss'] if emit_audit else None),
            props=dict(rho_cp_A=r['final_rho_cp'][0], rho_cp_B=r['final_rho_cp'][1], u_A_in_mps=cfg['u_A'], T_in_A_K=cfg['T_inA'])),
        _native_applicability=r['_native_applicability'], diagnostics=diags, df_metadata=df_metadata,
        model_roles=case.metadata['model_roles'],
        reporting_reference={k: diags[k] for k in ('Q', 'dP_A', 'dP_B', 'T_out_A', 'T_out_B')})
    metadata['execution_record'] = execution_record('cpp', backend_version, metadata, roles=case.metadata['model_roles'], **r['execution_facts'])
    return FieldResult(
        result_id=str(uuid4()), case_id=case.case_id, backend_id='cpp', backend_version=backend_version,
        grid=case.grid, fields=fields, field_metadata=field_metadata, model_refs=case.model_refs,
        boundary_fluxes=dict(
            mass_A=None if mass[0][0] is None else mass[0], mass_B=None if mass[1][0] is None else mass[1],
            mass_unit='kg/s', mass_axes=('x-face', 'y-face', 'z-face'), mass_sign='positive along physical coordinate axis',
            state='last thermal input', model_h=None if r['model_h'] is None else r['model_h']['_native_model_h'],
            true_h=true_h, report=report, energy=r.get('physical_ledger'),
            face_velocity_A=r['face_velocity'][0], face_velocity_B=r['face_velocity'][1] if has_b else None,
            **({'temperature': r['temperature_evidence']} if 'temperature_evidence' in r else {})),
        pressure_evidence=pressure,
        run_status=dict(execution='completed', converged=r['converged'], outer_index=r['outer_index']),
        metadata=metadata)
