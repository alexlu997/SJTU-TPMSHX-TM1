"""Adapt form queries to their physical and design owners."""
from contextlib import contextmanager

from tm1.applications.protocol.framing import ProtocolError

GEOMETRY_KEYS = {
    'epsilon': 'porosity_frac', 'epsilon_A': 'porosity_A_frac', 'epsilon_B': 'porosity_B_frac',
    'A_0': 'a_s_1_m', 'D_h': 'D_h_m', 'K_ss': 'K_ss_W_mK',
}
POINT_KEYS = {
    **GEOMETRY_KEYS, 'Re': 'Re', 'Nu': 'Nu', 'K_df': 'K_df_m2', 'cF_df': 'cF_df_1_m',
    'dP_per_L': 'dP_per_L_Pa_m', 'H_sf': 'H_sf_W_m2K', 'K_ff': 'K_ff_W_mK',
    'rho': 'rho_kg_m3', 'mu': 'mu_Pa_s', 'k_f': 'k_f_W_mK',
}


def _validate_wall_cell(cell, wall):
    """Identify the wall field for a gross dimension error. The model owns the pore and table limits."""
    if wall >= cell:
        raise ProtocolError(-32000, 'input.invalid', 'Use a wall thinner than the cell length.', field='t_wall_mm')


@contextmanager
def _physical_input(field, correction):
    try:
        yield
    except ValueError as exc:
        diagnostic = getattr(exc, 'diagnostic', None)
        if type(exc) is not ValueError or diagnostic is not None and diagnostic['code'] != 'stage.invalid_input':
            raise
        # Keep the native input diagnostic as the cause of the public field correction.
        details = {'causes': [diagnostic]} if diagnostic is not None else {}
        message = correction if diagnostic is not None else f'{correction} {exc}'
        raise ProtocolError(-32000, 'input.invalid', message, field=field, **details) from exc


def geometry(topology, L_cell_mm, t_wall_mm, k_s_W_mK, geometry_model):
    _validate_wall_cell(L_cell_mm, t_wall_mm)
    if geometry_model == 'co2':
        from tm1.physical_models.co2_correlations import geometry as calculate
    else:
        from tm1.physical_models.tpms_calc import geometry as calculate
    with _physical_input('geometry', 'Check the cell length and wall thickness for this geometry model.'):
        result = calculate(topology, L_cell_mm, t_wall_mm, k_s_W_mK)
    return {name: result[key] for key, name in GEOMETRY_KEYS.items()}


def suggest_grid(dimension, L_dom_m, H_dom_m, D_h_m, *, alpha=None, Lz_m=None, port_wall_refine=False, ports=()):
    if dimension == 2:
        from tm1.physical_models.tpms_calc import adaptive_grid
        nx, ny = adaptive_grid(L_dom_m, H_dom_m, D_h_m, alpha)
        return dict(Nx=nx, Ny=ny, Nz=1)
    from tm1.physical_models.grid import suggest_grid_3d
    # The protocol gives each port coordinate in metres. The owner uses the stored BC names.
    ports = [{k.removesuffix('_m'): v for k, v in port.items()} for port in ports]
    nx, ny, nz = suggest_grid_3d(L_dom_m, H_dom_m, Lz_m, D_h_m, port_wall_refine=port_wall_refine, ports=ports)
    return dict(Nx=nx, Ny=ny, Nz=nz)


def tpms_point(topology, L_cell_mm, t_wall_mm, u_mps, T_in_K, P_in_Pa, k_s_W_mK, fluid,
               sco2_nu, co2_geometry, df_mode):
    _validate_wall_cell(L_cell_mm, t_wall_mm)
    from tm1.data_types.compute_config import Sco2NuConfig
    from tm1.physical_models.design_fluids import nu_re_window
    from tm1.physical_models.tpms_calc import compute
    selection = Sco2NuConfig(**sco2_nu)
    try:
        selection.validate()
    except ValueError as exc:
        raise ProtocolError(-32000, 'input.invalid', str(exc), field='sco2_nu') from exc
    with _physical_input('inlet', 'Check the cell dimensions and inlet conditions for the selected fluid.'):
        point = compute(topology, L_cell_mm, t_wall_mm, u_mps, T_in_K, P_in_Pa, k_s_W_mK,
                        fluid_type=fluid, sco2_nu=selection, co2_geometry=co2_geometry, df_mode=df_mode)
    return {**{name: point[key] for key, name in POINT_KEYS.items()}, 're_window': list(nu_re_window(fluid))}


def _config(data):
    # The GUI asks for preflight findings before full validation. Use the normalized decoder.
    from tm1.data_types.compute_config import ComputeConfig, _decode_canonical_settings
    return ComputeConfig(**_decode_canonical_settings(ComputeConfig, data, prepared_grid=False))


def resolve_inlet_flow(config, include_mass_flows=False):
    from tm1.preprocess.api import prepare_inlet_mass_capacities, resolve_inlet_flow_config

    cfg = _config(config)
    resolved = resolve_inlet_flow_config(cfg)
    result = dict(u_A_mps=resolved.fluid_A.u_mps, u_B_mps=resolved.fluid_B.u_mps)
    if include_mass_flows:
        fluids = {'A': cfg.fluid_A, 'B': cfg.fluid_B}
        capacities = (prepare_inlet_mass_capacities(cfg)
                      if any(f.mass_flow_kg_s is None for f in fluids.values()) else {})
        for side, fluid in fluids.items():
            result[f'mass_flow_{side}_kg_s'] = (fluid.mass_flow_kg_s if fluid.mass_flow_kg_s is not None
                                                else fluid.u_mps * capacities[side])
    return result


def preflight(config):
    from tm1.preprocess.preflight import InvalidGeometryError, preflight_config
    try:
        report = preflight_config(_config(config))
    except InvalidGeometryError as exc:
        raise ProtocolError(-32000, 'input.invalid', str(exc), field='geometry') from exc
    return {name: [dict(code=None, message=text, details={}) for text in getattr(report, name)]
            for name in ('errors', 'warnings', 'info')}


def warm_geometry():
    from tm1.data_types.compute_config import GeometryConfig
    from tm1.physical_models.df_surrogate.predict import predict_K_cF
    from tm1.physical_models.tpms_calc import geometry
    g = GeometryConfig()
    geometry(g.tpms, g.L_cell_mm, g.t_wall_mm, g.k_s_W_mK)
    predict_K_cF(g.tpms, g.L_cell_mm, g.t_wall_mm, 0.4)
