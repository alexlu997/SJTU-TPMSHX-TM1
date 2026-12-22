from __future__ import annotations

import json
import subprocess
import sys

import pytest

from tm1.api import (
    API_VERSION,
    SCHEMA_VERSION,
    design_multi_fidelity,
    json_schemas,
    simulate,
    validate_config,
)


def _sample_3d_config() -> dict:
    return {
        'fluid_A': {'type': 'air', 'u_mps': 5.0, 'T_in_K': 380.0, 'P_in_Pa': 101325.0},
        'fluid_B': {'type': 'water', 'u_mps': 0.5, 'T_in_K': 300.0, 'P_in_Pa': 200000.0},
        'geometry': {
            'tpms': 'Gyroid',
            'L_dom_m': 0.06,
            'H_dom_m': 0.05,
            'Lz_m': 0.05,
            'L_cell_mm': 7.0,
            't_wall_mm': 0.6,
            'k_s_W_mK': 16.0,
            'delta_levelset': 0.0,
        },
        'solver': {'Nx': 8, 'Ny': 8, 'Nz': 4},
        'bc_A': {'dir': 0, 'in_ctr': 0.025, 'in_w': 0.05, 'out_ctr': 0.025, 'out_w': 0.05},
        'bc_B': {'dir': 1, 'in_ctr': 0.025, 'in_w': 0.05, 'out_ctr': 0.025, 'out_w': 0.05},
        'df_mode': 'cfd_smooth',
        'envelope_mode': 'warn',
    }


def test_json_schemas_complete_and_serializable():
    bundle = json_schemas()
    assert bundle['api_version'] == API_VERSION
    assert bundle['schema_version'] == SCHEMA_VERSION
    schemas = bundle['schemas']
    assert set(schemas) == {
        'simulate_request',
        'simulate_response',
        'multi_fidelity_request',
        'multi_fidelity_response',
    }
    for schema in schemas.values():
        assert schema['$schema'] == 'https://json-schema.org/draft/2020-12/schema'
        assert schema['type'] == 'object'
    encoded = json.dumps(bundle, allow_nan=False)
    assert '"TM1SimulateRequest"' in encoded


def test_validate_config_accepts_valid_and_reports_invalid():
    ok = validate_config(_sample_3d_config())
    assert ok['valid'] is True
    assert ok['dimension'] == 3
    assert ok['grid'] == [8, 8, 4]
    assert ok['fluids'] == {'A': 'air', 'B': 'water'}

    bad = _sample_3d_config()
    bad['geometry']['L_dom_m'] = -0.1
    res = validate_config(bad)
    assert res['valid'] is False
    assert res['errors']


def test_validate_config_reports_removed_wall_refinement():
    for name in ('port_wall_refine', 'wall_refine_3d'):
        config = _sample_3d_config()
        config['flags'] = {name: False}
        result = validate_config(config)
        assert result['valid'] is False
        error, = result['errors']
        assert error.startswith('ValueError:') and f'flags.{name}' in error


def test_simulate_returns_strict_json_payload():
    out = simulate(_sample_3d_config())
    assert out['api_version'] == API_VERSION
    assert out['dimension'] == 3
    assert out['converged'] is True
    assert out['ok'] is True
    assert out['Q_unit'] == 'W'
    assert out['Q_W'] > 0.0
    assert out['dP_A_Pa'] > 0.0
    assert out['dP_B_Pa'] > 0.0
    assert 300.0 < out['T_out_A_K'] < 380.0
    assert 300.0 < out['T_out_B_K'] < 380.0
    # Strict JSON encoding must reject NaN/Infinity and succeed cleanly.
    decoded = json.loads(json.dumps(out, allow_nan=False))
    assert decoded['Q_W'] == out['Q_W']


def test_design_multi_fidelity_api_custom_ports():
    req = {
        'cases': [{
            'case': 1,
            'hot_fluid': 'air',
            'cold_fluid': 'water',
            'mdot_h': 0.015,
            'mdot_c': 0.15,
            'T_in_h': 380.0,
            'T_in_c': 300.0,
            'P_in_h': 101325.0,
            'P_in_c': 200000.0,
            'Q': 450.0,
            'dPlim_h': 0.08,
            'dPlim_c': 0.05,
        }],
        'port_template': {
            'kind': 'partial_template',
            'side_B': {'dir': 2, 'in_ctr_frac': 0.25, 'in_w_frac': 0.30, 'out_ctr_frac': 0.75, 'out_w_frac': 0.30},
        },
        'mode': 'fixed',
        'arrangement': 'cross',
        'cell': ['Gyroid', 7.0, 0.6],
        'coarse_grid': [10, 10, 8],
        'resize_iterations': 1,
        'fine_check': False,
    }
    with pytest.raises(ValueError, match='port_wall_refine'):
        design_multi_fidelity(dict(req, port_wall_refine=False))
    out = design_multi_fidelity(req)
    assert out['api_version'] == API_VERSION
    assert out['l0_feasible_shortlist'] == 1
    assert len(out['l1_candidates']) == 1
    decoded = json.loads(json.dumps(out, allow_nan=False))
    assert decoded['port_template']['kind'] == 'partial_template'


def test_cli_schemas_and_validate():
    proc = subprocess.run(
        [sys.executable, '-m', 'tm1.api', 'schemas'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed['api_version'] == API_VERSION

    proc_val = subprocess.run(
        [sys.executable, '-m', 'tm1.api', 'validate'],
        input=json.dumps(_sample_3d_config()),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_val.returncode == 0, proc_val.stderr
    assert json.loads(proc_val.stdout)['valid'] is True
