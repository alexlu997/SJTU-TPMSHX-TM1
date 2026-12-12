"""Read fixed model data without importing numerical implementations."""
from importlib.resources import files
import json
import math
from threading import Lock


CO2_RESOURCE = files('tm1.model_configs') / 'co2_segment2_v1.json'
_packaged_data = {}
_resource_lock = Lock()


# These versions identify the extracted V2 formulas, not experimental accuracy.
MODEL_VERSIONS = {
    'quick_design': 'v2-5f1cafb',
    'fluid': 'v2-5f1cafb',
    'co2_fluid': 'co2-fixed-factors-20261009-v1',
    'co2_geometry': 'co2-segment2-20261002-v1',
    'geometry': 'v2-5f1cafb',
    'darcy_forchheimer': 'cfd_full_core_3cell_fixed_v2',
}


_SCALARS = {
    'constants': ('gas_constant', 'air_molar_mass', 'standard_pressure_pa',
                  'celsius_zero_K', 'model_h_reference_K'),
    'air': ('max_pressure_Pa',),
    'water': ('cp',),
    'nu': ('pr_air', 'roughness_factor', 'laminar_floor'),
    'envelope': ('r_air_default', 'gamma_air', 'pressure_floor_pa'),
    'geometry': ('area_correction',),
    'quick_design': ('k_s', 'tol'),
    'co2_application': ('pressure_multiplier', 'nu_multiplier'),
    'native_controls': ('inlet_pressure_relative_tolerance', 'outer_tol_K', 'model_h_relaxation',
                        'enthalpy_temperature_tol_K'),
}
_VECTORS = {
    'air': {'cp_coefficients': 3, 'sutherland': 3, 'conductivity': 3,
            'temperature_range_K': 2, 'cp_temperature_range_K': 2},
    'water': {'density': 3, 'viscosity': 5, 'conductivity': 2, 'temperature_range_K': 2},
    'nu': {'air_re_range': 2, 'water_re_range': 2, 'sco2_re_range': 2},
    'sco2': {'temperature_range_K': 2, 'pressure_range_Pa': 2},
    'design_nu_reference_states': {'water': 2, 'sco2': 2},
}


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')


def _vector(value, size, name):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f'{name} requires {size} coefficients')
    for item in value:
        _number(item, name)


def _cached_resource(reader):
    with _resource_lock:
        if reader not in _packaged_data:
            _packaged_data[reader] = reader()
        return _packaged_data[reader]


def _copy_json(value):
    """Copy the containers in a validated JSON value."""
    if isinstance(value, dict):
        return {key: _copy_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_json(item) for item in value]
    return value


def _read_model_parameters():
    data = json.loads((files('tm1.model_configs') / 'model_parameters_v1.json').read_text(encoding='utf-8'))
    if not isinstance(data, dict) or data.get('schema_version') != 'tm1_model_parameters_v1':
        raise ValueError('unsupported model parameter resource schema')
    for name in ('discrete_zones', 'levelset_offset'):
        fluids = data['geometry_restrictions'][name]
        if not isinstance(fluids, list) or any(fluid not in ('sco2', 'co2') for fluid in fluids):
            raise ValueError(f'invalid geometry restriction: {name}')
    for section in set(_SCALARS) | set(_VECTORS):
        if not isinstance(data.get(section), dict):
            raise ValueError(f'missing model parameter section: {section}')
    for section, names in _SCALARS.items():
        for name in names:
            value = data[section].get(name)
            _number(value, f'{section}.{name}')
            if value <= 0.:
                raise ValueError(f'{section}.{name} must be positive')
    outer_limit = data['native_controls'].get('max_outer_ltne_2d')
    if type(outer_limit) is not int or outer_limit < 2:
        raise ValueError('native_controls.max_outer_ltne_2d must be an integer of at least 2')
    if data['native_controls'].get('enthalpy_algorithm') != 'temperature_sou':
        raise ValueError('the full solver requires a supported default energy algorithm')
    for section, entries in _VECTORS.items():
        for name, size in entries.items():
            value = data[section].get(name)
            _vector(value, size, f'{section}.{name}')
            if 'range' in name and not 0. < value[0] < value[1]:
                raise ValueError(f'{section}.{name} requires increasing positive bounds')
    for name, columns in (('air_coefficients', ('c', 'a', 'd')),
                          ('water_coefficients', ('c', 'a')),
                          ('sco2_coefficients', ('c', 'a', 'd'))):
        table = data['nu'].get(name)
        if not isinstance(table, dict) or set(table) != {'Diamond', 'Gyroid'}:
            raise ValueError(f'nu.{name} requires Diamond and Gyroid')
        for topology, row in table.items():
            if not isinstance(row, dict) or set(row) != set(columns):
                raise ValueError(f'nu.{name}.{topology} requires {columns}')
            for key in columns:
                _number(row[key], f'nu.{name}.{topology}.{key}')
    for name in ('level_set_coefficients', 'solid_tortuosity'):
        table = data['geometry'].get(name)
        if not isinstance(table, dict) or set(table) != {'Diamond', 'Gyroid'}:
            raise ValueError(f'geometry.{name} requires Diamond and Gyroid')
        for topology, value in table.items():
            _vector(value, 2, f'geometry.{name}.{topology}')
    quick = data['quick_design']
    for name in ('nx', 'geometry_resolution'):
        value = quick.get(name)
        if type(value) is not int or value <= 0:
            raise ValueError(f'quick_design.{name} must be a positive integer')
    arrangements = quick.get('arrangements')
    if not isinstance(arrangements, dict) or set(arrangements) != {'cross', 'counter'}:
        raise ValueError('quick_design.arrangements requires cross and counter')
    for name, row in arrangements.items():
        if not isinstance(row, dict) or set(row) != {'dirB', 'ny', 'nz', 'alpha', 'maxit', 'qtol', 'chunk'}:
            raise ValueError(f'quick_design.arrangements.{name} has invalid controls')
        for key in ('dirB', 'ny', 'nz', 'maxit', 'chunk'):
            value = row[key]
            if key == 'chunk' and value is None:
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f'quick_design.arrangements.{name}.{key} must be a positive integer')
        if row['dirB'] != (2 if name == 'cross' else 1):
            raise ValueError(f'quick_design.arrangements.{name}.dirB disagrees with the arrangement')
        for key in ('alpha', 'qtol'):
            value = row[key]
            if key == 'qtol' and value is None:
                continue
            _number(value, f'quick_design.arrangements.{name}.{key}')
            if value <= 0. or key == 'alpha' and value > 1.:
                raise ValueError(f'quick_design.arrangements.{name}.{key} is outside its bounds')
    if not isinstance(data['co2_application'].get('version'), str) or not data['co2_application']['version']:
        raise ValueError('CO2 application version is required')
    return data


def load_model_parameters():
    """Return a fresh copy of the validated model parameters."""
    return _copy_json(_cached_resource(_read_model_parameters))


def air_max_pressure_pa():
    """Return the exclusive upper pressure limit in Pa for ideal-gas air inlets."""
    return float(_cached_resource(_read_model_parameters)['air']['max_pressure_Pa'])


def air_pressure_limit_error(side=None):
    """Return the air inlet pressure error text with the configured limit and unit."""
    limit_mpa = air_max_pressure_pa() / 1e6
    prefix = (f'Air fluid {side}' if side in ('A', 'B')
              else f'Air {side}' if side else 'Air')
    return f'{prefix} inlet pressure must be < {limit_mpa:g} MPa'


def air_pressure_limit_error_zh(side=None):
    """Return the Chinese GUI air inlet pressure error text from the same limit."""
    limit_mpa = air_max_pressure_pa() / 1e6
    prefix = (f'空气流体 {side} ' if side in ('A', 'B')
              else f'空气{side}' if side else '空气')
    return f'{prefix}入口压力须 < {limit_mpa:g} MPa'


def load_quick_design_parameters():
    """Return fresh Quick Design defaults with unresolved optional controls."""
    return _copy_json(_cached_resource(_read_model_parameters)['quick_design'])


def load_co2_coefficients(path=None):
    """Return fresh coefficients. Read and validate an explicit source on each call."""
    if path is None:
        return _copy_json(_cached_resource(_read_co2_coefficients))
    return _read_co2_coefficients(path)


def _read_co2_coefficients(path=None):
    source = CO2_RESOURCE if path is None else path
    data = json.loads(source.read_text(encoding='utf-8'))
    if data['model_version'] != 'co2-segment2-20261002-v1' or data['segment'] != 2:
        raise ValueError('CO2 coefficient resource/version mismatch')
    if set(data['topologies']) != {'Diamond', 'Gyroid'}:
        raise ValueError('CO2 requires both supported topologies')
    bounds = data.get('bounds')
    if not isinstance(bounds, dict):
        raise ValueError('CO2 bounds are required')
    re_range = bounds.get('Re')
    _vector(re_range, 2, 'CO2 bounds.Re')
    if not 0. < re_range[0] < re_range[1]:
        raise ValueError('CO2 bounds.Re requires increasing positive bounds')
    for model in data['topologies'].values():
        theta = model['Nu']['parameters']['theta']
        try:
            valid = (isinstance(theta, list) and len(theta) == 5
                     and all(math.isfinite(float(v)) for v in theta))
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise ValueError('CO2 Nu requires five finite coefficients')
    return data


def df_geometry_limits(domain, separator):
    length, wall = domain['L_nodes_mm'], domain['t_nodes_mm']
    return (f'{length[0]:g} <= L <= {length[-1]:g} mm' + separator
            + f'{wall[0]:g} <= t <= {wall[-1]:g} mm')


def fixed_geometry_error():
    domain = _cached_resource(_read_preparation_df_parameters)['domain']
    return 'geometry is outside the fixed sCO2 CFD grid: ' + df_geometry_limits(domain, ' and ')


def load_preparation_df_parameters():
    """Return a fresh copy of the validated preparation data."""
    return _copy_json(_cached_resource(_read_preparation_df_parameters))


def df_transfer_flag_name(label: str) -> str | None:
    """Match the complete recorded reason to a known transfer flag."""
    hx = _cached_resource(_read_preparation_df_parameters)['hx']
    return {
        'size transfer': 'size_transfer',
        'unknown port transfer': 'port_transfer',
        'geometry transfer of drag calibration (water, single geometry source)': 'geometry_extrapolation',
        hx['gyroid_air_geometry_transfer']: 'geometry_extrapolation',
    }.get(label)


def _read_preparation_df_parameters():
    data = json.loads((files('tm1.model_configs') / 'preparation_df_v1.json').read_text(encoding='utf-8'))
    if (not isinstance(data, dict) or data.get('schema_version') != 'tm1_preparation_df_v1'
            or data.get('method') != 'cfd_full_core_3cell_fixed_v2'):
        raise ValueError('unsupported preparation D-F resource schema or method')
    for section, key, count in (('domain', 'L_nodes_mm', None), ('domain', 't_nodes_mm', None),
                                ('air_specimen', 'L_nodes_mm', 2), ('air_specimen', 't_nodes_mm', 3)):
        nodes = data[section][key]
        if count is None:
            if not isinstance(nodes, list) or len(nodes) < 2:
                raise ValueError(f'{section}.{key} requires at least two nodes')
            count = len(nodes)
        _vector(nodes, count, f'{section}.{key}')
        if nodes[0] <= 0. or any(a >= b for a, b in zip(nodes, nodes[1:])):
            raise ValueError(f'{section}.{key} requires increasing positive nodes')
    for value in (data['bracket_relative_tolerance'], data['hx']['geometry_absolute_tolerance_mm'],
                  data['hx']['velocity_absolute_tolerance_mps']):
        _number(value, 'preparation D-F tolerance')
        if value <= 0.:
            raise ValueError('preparation D-F tolerances must be positive')
    _vector(data['hx']['geometry_mm'], 2, 'HX geometry')
    if any(value <= 0. for value in data['hx']['geometry_mm']):
        raise ValueError('HX geometry must be positive')
    _vector(data['hx']['domain_m'], 3, 'HX domain')
    if any(value <= 0. for value in data['hx']['domain_m']):
        raise ValueError('HX domain must be positive')
    for topology in ('Diamond', 'Gyroid'):
        rows = data['air_specimen']['sf'][topology]
        if not isinstance(rows, list) or len(rows) != 2:
            raise ValueError('air specimen factors require two length rows')
        for row in rows:
            _vector(row, 3, 'air specimen factors')
            if any(value <= 0. for value in row):
                raise ValueError('air specimen factors must be positive')
    for fluid in ('air', 'water', 'sco2'):
        for topology in ('Diamond', 'Gyroid'):
            factor = data['hx']['sf'][fluid][topology]
            _number(factor, 'HX factor')
            if factor <= 0.:
                raise ValueError('HX factors must be positive')
            for name in ('calibration_u_mps', 'application_u_mps', 'runtime_u_mps'):
                bounds = data['hx'][name][fluid][topology]
                _vector(bounds, 2, f'HX {name}')
                if not 0. < bounds[0] < bounds[1]:
                    raise ValueError(f'HX {name} requires increasing positive bounds')
    if not isinstance(data['hx']['application_scope'], str) or not data['hx']['application_scope']:
        raise ValueError('HX application scope is required')
    reason = data['hx']['gyroid_air_geometry_transfer']
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('Gyroid air geometry transfer requires a reason')
    calibration = data['hx']['gyroid_air_calibration']
    if not isinstance(calibration, dict) or not calibration or any(
            not isinstance(value, str) or not value for value in calibration.values()):
        raise ValueError('Gyroid air calibration data require nonempty text')
    return data
