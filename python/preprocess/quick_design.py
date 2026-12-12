"""Prepare a Quick Design case and query its inlet pressure fractions."""
from dataclasses import asdict
from functools import partial
import inspect
from types import SimpleNamespace
import warnings

import numpy as np

from tm1.cpp_interface.quick_preparation import quick_side_selection, run_preparation
from tm1.data_types.compute_config import validate_air_inlet_pressure
from tm1.data_types.model_refs import ModelRef
from tm1.data_types.numeric_inputs import reject_boolean
from tm1.model_configs.model_parameters import MODEL_VERSIONS, fixed_geometry_error, load_quick_design_parameters
from tm1.physical_models import fluid_props as registry, tpms_geometry
from tm1.physical_models.df_surrogate.backend import resolve_method
from tm1.run_control.run_environment import _resolve_chi_s, capture_environment
from tm1.run_control.diagnostics import diagnostic_record
from tm1.run_control.run_warnings import range_context, record_range


_Parameters = load_quick_design_parameters()
K_STEEL, LTNE_TOL = _Parameters['k_s'], _Parameters['tol']
_FLUIDS = ('air', 'water', 'sco2', 'co2')
_DF_MODE_CODES = {'cfd_smooth': 0, 'experimental': 1}


def _df_mode_code(df_mode: str) -> int:
    if df_mode not in _DF_MODE_CODES:
        raise ValueError(f"unsupported quick-design df_mode: {df_mode!r}; expected 'cfd_smooth' or 'experimental'")
    return _DF_MODE_CODES[df_mode]


def resolve_study_drag_basis(cases, combos, df_mode: str = 'cfd_smooth') -> dict:
    """Resolve one consistent drag basis across all candidates of a Quick Design study."""
    _df_mode_code(df_mode)
    if df_mode == 'cfd_smooth':
        return dict(
            requested_df_mode='cfd_smooth',
            effective_df_mode='cfd_smooth',
            stayed_smooth=False,
            reason='',
            sides=None,
            refine_bounds=None,
        )
    fluid_pairs = []
    for case in cases:
        pair = (_fluid_name(case.hot_fluid), _fluid_name(case.cold_fluid))
        if pair not in fluid_pairs:
            fluid_pairs.append(pair)

    side_keys = {'A': {}, 'B': {}}
    sample_sides = {'A': None, 'B': None}
    unsupported_reasons = []
    for topo, l_mm, t_mm in combos:
        for hot_fluid, cold_fluid in fluid_pairs:
            for side, fluid in (('A', hot_fluid), ('B', cold_fluid)):
                sel = quick_side_selection(topo, fluid, l_mm, t_mm)
                if not sel['supported']:
                    msg = f'{topo}({l_mm:g}/{t_mm:g}) side {side} ({fluid}): {sel["reason"]}'
                    if msg not in unsupported_reasons:
                        unsupported_reasons.append(msg)
                    continue
                key = (fluid, sel['campaign'], sel['scope'])
                side_keys[side].setdefault(key, sel)
                if sample_sides[side] is None:
                    sample_sides[side] = dict(
                        fluid=fluid, campaign=sel['campaign'], scope=sel['scope'],
                    )

    if unsupported_reasons:
        return dict(
            requested_df_mode='experimental',
            effective_df_mode='cfd_smooth',
            stayed_smooth=True,
            reason='Quick design stayed smooth: ' + '; '.join(unsupported_reasons[:4]),
            sides=None,
            refine_bounds=None,
        )

    mixed = []
    for side in ('A', 'B'):
        if len(side_keys[side]) > 1:
            labels = ', '.join(f'{fluid}/{camp}/{scope}' for fluid, camp, scope in side_keys[side])
            mixed.append(f'side {side} mixes [{labels}]')
    if mixed:
        return dict(
            requested_df_mode='experimental',
            effective_df_mode='cfd_smooth',
            stayed_smooth=True,
            reason='Quick design stayed smooth to avoid mixing drag bases: ' + '; '.join(mixed),
            sides=None,
            refine_bounds=None,
        )

    # Compute continuous (L, t) bounds that preserve the selected single drag basis for refine=True.
    from tm1.model_configs.model_parameters import load_preparation_df_parameters
    df_params = load_preparation_df_parameters()
    l_lo, l_hi = 4.0, 8.0
    t_lo, t_hi = 0.3, 0.6
    for side in ('A', 'B'):
        info = sample_sides[side]
        if info is None:
            continue
        if info['fluid'] == 'air' and info['scope'] == 'core-calibrated':
            air_l = df_params['air_specimen']['L_nodes_mm']
            air_t = df_params['air_specimen']['t_nodes_mm']
            l_lo, l_hi = max(l_lo, float(air_l[0])), min(l_hi, float(air_l[-1]))
            t_lo, t_hi = max(t_lo, float(air_t[0])), min(t_hi, float(air_t[-1]))
        elif (info['fluid'] == 'air' and info['scope'] == 'HX-effective'
              and info['campaign'] != df_params['hx']['gyroid_air_calibration']['version']):
            # Only Diamond air requires the exact HX geometry during refinement.
            hx_l, hx_t = df_params['hx']['geometry_mm']
            l_lo, l_hi = float(hx_l), float(hx_l)
            t_lo, t_hi = float(hx_t), float(hx_t)
    return dict(
        requested_df_mode='experimental',
        effective_df_mode='experimental',
        stayed_smooth=False,
        reason='',
        sides=sample_sides,
        refine_bounds=((l_lo, l_hi), (t_lo, t_hi)),
    )


def candidate_drag_basis(cases, topo: str, l_mm: float, t_mm: float, study_basis: dict | None) -> dict | None:
    """Return this candidate's exact drag_basis record from the resolved study basis."""
    if study_basis is None or study_basis.get('requested_df_mode', 'cfd_smooth') == 'cfd_smooth':
        return None
    record = {k: v for k, v in study_basis.items() if k != 'refine_bounds'}
    if study_basis.get('stayed_smooth') or study_basis.get('effective_df_mode') != 'experimental':
        return record
    hot_fluid = _fluid_name(cases[0].hot_fluid)
    cold_fluid = _fluid_name(cases[0].cold_fluid)
    sides = {}
    for side, fluid in (('A', hot_fluid), ('B', cold_fluid)):
        sel = quick_side_selection(topo, fluid, l_mm, t_mm)
        sides[side] = dict(
            fluid=fluid,
            scale_K=1.0,
            scale_F=float(sel['scale_F']),
            campaign=str(sel['campaign']),
            scope=str(sel['scope']),
            geometry_transfer=bool(sel['geometry_transfer']),
        )
    record['sides'] = sides
    return record


def _format_drag_basis(state) -> dict | None:
    if state.df_mode == 'cfd_smooth':
        return None
    raw = getattr(state, 'drag_info', None)
    if raw is None:
        return None
    raw_sides, stayed_smooth, reason = raw
    sides = {}
    for side, fluid, entry in zip(('A', 'B'), state.fluids, raw_sides):
        scale_F, campaign, scope, geom_transfer = entry
        sides[side] = dict(
            fluid=fluid,
            scale_K=1.0,
            scale_F=float(scale_F),
            campaign=str(campaign),
            scope=str(scope),
            geometry_transfer=bool(geom_transfer),
        )
    return dict(
        requested_df_mode='experimental',
        effective_df_mode='cfd_smooth' if stayed_smooth else 'experimental',
        stayed_smooth=bool(stayed_smooth),
        reason=str(reason),
        sides=sides,
    )


def _bind_pressure_options(compressible, options):
    from tm1.physical_models.df_surrogate import predict as df

    function = df.predict_dP_compressible if compressible else df.predict_dP
    try:
        bound = inspect.signature(function).bind(*([None] * (9 if compressible else 8)), **options)
    except TypeError as problem:
        message = str(problem)
        if message.startswith('multiple values for argument'):
            message = 'got ' + message
        raise TypeError(f'{function.__name__}() {message}') from None
    bound.apply_defaults()
    return bound.arguments['method'], bound.arguments.get('strict', False)


def _fluid_name(fluid):
    name = fluid.strip().lower() if type(fluid) is str else None
    return name if name in _FLUIDS else registry.get(fluid).name


def _record_inlet(state, side, fluid, pressure, replay_events):
    events, limited, outlet_squared = pressure
    replay_events(events)
    if fluid == 'air' and limited:
        from tm1.physical_models.df_surrogate.predict import _record_pressure_limit, pressure_limit_message
        _record_pressure_limit(state.topo, state.l, state.t, outlet_squared, state.strict)
        if not state.full:                              # The pressure-only query keeps no typed records.
            return
        # Both sides share one displayed notice. The typed record keeps the observation of each side.
        state.records.append(diagnostic_record('df.pressure_limit', pressure_limit_message(
            outlet_squared, state.strict), dict(
            severity='warning', route='quick_design', stage='quick_preparation', source=('df_choke',),
            side=side, topology=state.topo, L_cell_mm=float(state.l), t_wall_mm=float(state.t),
            strict=state.strict, P_out_squared_Pa2=float(outlet_squared))))


def _observe(state, warn, ranges, events, pressures, collect, replay_events):
    from tm1.physical_models.tpms_props import _range_notice

    for label, side, bounds, temperature in ranges:
        name = label.decode('utf-8')
        values = np.asarray(temperature, dtype=float)
        with range_context(side='AB'[side], stage='design-dp-inlet', layout='scalar'):
            if record_range(('property', name), values, bounds, label=name, quantity='T', unit='K', collect=collect):
                continue
        message = _range_notice(name, temperature, temperature, *bounds)
        if message is not None:
            warn(message, UserWarning)
    replay = partial(replay_events, warn=warn)
    replay(events)
    for side, fluid, pressure in zip('AB', state.fluids, pressures):
        _record_inlet(state, side, fluid, pressure, replay)


def _operation(state, warn):
    return run_preparation(state, observe=partial(_observe, state, warn))


def _check_warm_start(ta, tb, ts):
    for side, field in (('A', ta), ('B', tb), ('solid', ts)):
        if field is None:
            continue
        if isinstance(field, memoryview) and field.format in ('?', 'O'):
            raise TypeError('native numeric input does not accept bool')
        reject_boolean(field)
        registry.check_finite_temperatures(
            field if side == 'A' else None,
            field if side == 'B' else None,
            field if side == 'solid' else None,
            where='design external warm start',
        )


def _state(case, topo, l, t, s, length, arrangement, height, *, init, conductivity, prop_model,
           tolerance, df_options, full, df_mode='cfd_smooth'):
    df_mode_code = _df_mode_code(df_mode)
    if topo not in tpms_geometry.TOPOLOGIES:
        raise ValueError(f"tpms_type must be 'Diamond' or 'Gyroid', got '{topo}'")
    for value in (l, t):
        reject_boolean(value)
        try:
            float(value)
        except (TypeError, ValueError) as problem:
            raise ValueError(fixed_geometry_error()) from problem
    if init is not None:
        _check_warm_start(*init)
    fluids = tuple(_fluid_name(getattr(case, name)) for name in ('hot_fluid', 'cold_fluid'))
    for side, fluid, pressure in zip(('hot', 'cold'), fluids, (case.P_in_h, case.P_in_c)):
        if fluid == 'air':
            validate_air_inlet_pressure(pressure, side=side, field='P_in_h' if side == 'hot' else 'P_in_c')
        elif fluid == 'sco2':
            registry._require_sco2_pressure(pressure)
        elif fluid == 'co2' and pressure is None:
            raise ValueError('CO2 requires absolute pressure P in Pa')
    strict = False
    if full:
        df_options = dict(method=resolve_method())
    else:
        options = dict(df_options or {})
        for fluid in fluids:
            method, selected = _bind_pressure_options(fluid == 'air', options)
            resolve_method(method)
            strict = strict or (fluid == 'air' and bool(selected))
    height = s if height is None else height
    values = (l, t, s, length, height, conductivity if full else K_STEEL, tolerance,
              case.mdot_h, case.mdot_c, case.T_in_h, case.T_in_c, case.P_in_h, case.P_in_c)
    return SimpleNamespace(case=case, topo=topo, l=l, t=t, s=s, length=length, height=height,
        arrangement=arrangement, prop_model=prop_model, init=init, fluids=fluids, values=values,
        chi=_resolve_chi_s(), strict=strict, df_options=df_options, full=full, records=[],
        df_mode=df_mode, df_mode_code=df_mode_code, drag_info=None)


def prepare_values(case, topo, l, t, s, Lx, arrangement='cross', *, init=None,
                   k_s=K_STEEL, prop_model='const', tol=LTNE_TOL, height=None,
                   df_mode='cfd_smooth'):
    """Return copied native fields and detached host snapshots for CaseData."""
    state = _state(case, topo, l, t, s, Lx, arrangement, height, init=init, conductivity=k_s,
                   prop_model=prop_model, tolerance=tol, df_options=None, full=True, df_mode=df_mode)
    output = _operation(state, lambda message, category=RuntimeWarning: warnings.warn(message, category))
    grid = dict(dimension=3, length_unit='m', axis_order=('x', 'y', 'z'))
    for axis, (widths, edges) in zip('xyz', output.axes):
        grid['d' + axis] = widths
        grid[axis + '_edges'] = edges
    fields = dict(eps=output.epsilon, eps_A=output.epsilon_a, K_ss=output.solid_conductivity)
    c = output.controls
    controls = dict(dirB=c.dir_b, alpha=c.alpha, maxit=c.max_iterations,
                    qtol=c.q_relative_tolerance if c.have_q_relative_tolerance else None,
                    chunk=c.chunk_iterations if c.have_chunk_iterations else None)
    fractions = output.fractions
    state.units = output.cell_length_m, output.wall_thickness_m
    state.geometry = dict(A_0=np.float64(output.area_density_per_m),
                          D_h=np.float64(output.hydraulic_diameter_m))
    state.config = asdict(case)
    state.operating = {name: getattr(case, name) for name in
        ('hot_fluid', 'cold_fluid', 'T_in_h', 'T_in_c', 'P_in_h', 'P_in_c', 'mdot_h', 'mdot_c')}
    state.environment = capture_environment()
    state.model_refs = (ModelRef('quick_design', MODEL_VERSIONS['quick_design']),
        ModelRef('fluid', MODEL_VERSIONS['fluid'], {'fluid': case.hot_fluid}),
        ModelRef('fluid', MODEL_VERSIONS['fluid'], {'fluid': case.cold_fluid}))
    return state, grid, fields, controls, fractions


def pressure_fractions(case, topo, l, t, s, Lx, arrangement='cross', height=None, *, df_options=None,
                       df_mode='cfd_smooth'):
    """Query analytical inlet pressure fractions without allocating thermal fields."""
    state = _state(case, topo, l, t, s, Lx, arrangement, height, init=None, conductivity=K_STEEL,
                   prop_model='const', tolerance=LTNE_TOL, df_options=df_options, full=False, df_mode=df_mode)
    return _operation(state, lambda message, category=RuntimeWarning: warnings.warn(message, category))


def prepare_quick_design(case, topo, l, t, s, Lx, arrangement='cross', *,
                         case_id, init=None, k_s=K_STEEL, prop_model='const',
                         tol=LTNE_TOL, height=None, df_mode='cfd_smooth'):
    from tm1.data_types.case_data import CaseData
    state, grid, fields, controls, fractions = prepare_values(
        case, topo, l, t, s, Lx, arrangement, init=init, k_s=k_s,
        prop_model=prop_model, tol=tol, height=height, df_mode=df_mode)
    drag_basis = _format_drag_basis(state)
    params = dict(operating_point=state.operating, topology=topo,
                  L_cell_m=state.units[0], t_wall_m=state.units[1], Lx=Lx,
                  s=s, height=state.height, k_s=k_s,
                  A_0=state.geometry['A_0'], D_h=state.geometry['D_h'],
                  arrangement=arrangement, prop_model=prop_model, tol=tol,
                  controls=controls, initial_fields=init, df_options=state.df_options,
                  _environment=state.environment,
                  inlet_pressure_fractions=dict(zip(('A', 'B'), fractions)))
    if drag_basis is not None:
        params['df_mode'] = df_mode
        params['drag_basis'] = drag_basis
    return CaseData(
        case_id=case_id, config_snapshot=state.config, grid=grid, design_fields=fields,
        parameters=params,
        model_refs=state.model_refs,
        metadata=dict(mode='quick_design', model='plug_ltne_analytic_dp_v1',
                      quantity_basis='total', geometry_resolution=_Parameters['geometry_resolution'],
                      thermal_kernel=('2d_delegation' if fields['eps'].shape[2] == 1 else '3d'),
                      diagnostic_records=tuple(state.records),
                      applicability='Sizing approximation; prescribed velocity, analytical inlet-state dP; not full SIMPLE or experimental validation.'))
