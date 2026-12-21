"""Stable, stateless JSON API facade for automation, inverse modeling, and MCP/agent tools.

This module wraps the canonical ComputeConfig/ComputeResult contract and the
multi-fidelity 3D design service with deterministic JSON serialization and
machine-readable JSON Schema (Draft 2020-12) descriptors. It never imports Qt.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import sys
from typing import Any

from tm1.applications.design.cases import DesignCase
from tm1.applications.design.multi_fidelity import (
    DEFAULT_COARSE_SCREEN_GRID,
    MULTI_FIDELITY_FORMAT,
    multi_fidelity_design,
)
from tm1.applications.result_adapter import compute_result
from tm1.data_types.compute_config import ComputeConfig
from tm1.run_control.module_ports import RunControl

API_VERSION = '1.0'
SCHEMA_VERSION = 'tm1_api_v1'
_JSON_SCHEMA_DRAFT = 'https://json-schema.org/draft/2020-12/schema'


def _json_safe(value: Any) -> Any:
    """Convert nested results and NumPy scalars into strict finite JSON values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, 'item') and callable(value.item):
        return _json_safe(value.item())
    if hasattr(value, 'tolist') and callable(value.tolist):
        return _json_safe(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _as_compute_config(config: Mapping[str, Any] | ComputeConfig) -> ComputeConfig:
    if isinstance(config, ComputeConfig):
        return config
    if isinstance(config, Mapping):
        return ComputeConfig.from_dict(dict(config))
    raise TypeError('config must be a ComputeConfig or mapping')


def validate_config(config: Mapping[str, Any] | ComputeConfig) -> dict[str, Any]:
    """Parse and validate a ComputeConfig payload without running a solve."""
    try:
        cc = _as_compute_config(config)
    except Exception as exc:
        return {
            'api_version': API_VERSION,
            'valid': False,
            'errors': [f'{type(exc).__name__}: {exc}'],
        }
    return {
        'api_version': API_VERSION,
        'valid': True,
        'dimension': 3 if cc.is_3d else 2,
        'pipeline': 'Pipeline3D' if cc.is_3d else 'Pipeline2D',
        'grid': [int(cc.solver.Nx), int(cc.solver.Ny), int(cc.solver.Nz)],
        'df_mode': cc.df_mode,
        'fluids': {'A': cc.fluid_A.type, 'B': cc.fluid_B.type},
        'errors': [],
    }


def simulate(
    config: Mapping[str, Any] | ComputeConfig,
    *,
    control: RunControl | None = None,
) -> dict[str, Any]:
    """Run a single 2D or 3D coupled solve and return a deterministic JSON payload."""
    cc = _as_compute_config(config)
    res = compute_result(cc, control=RunControl() if control is None else control)
    diag = res.diagnostics or {}
    conv_detail = diag.get('convergence_detail') or {}
    metric_status = (res.metadata or {}).get('metric_status') or {}
    ok = (
        bool(res.converged)
        and bool(diag.get('envelope_valid', True))
        and bool(conv_detail.get('outer_converged', True))
        and all(status == 'available' for status in metric_status.values())
    )
    payload = {
        'api_version': API_VERSION,
        'ok': ok,
        'dimension': 3 if cc.is_3d else 2,
        'converged': bool(res.converged),
        'Q_W': res.Q_W,
        'Q_unit': (res.metadata or {}).get('units', {}).get('Q', 'W' if cc.is_3d else 'W/m'),
        'dP_A_Pa': res.dP_A_Pa,
        'dP_B_Pa': res.dP_B_Pa,
        'T_out_A_K': res.T_out_A_K,
        'T_out_B_K': res.T_out_B_K,
        'envelope_valid': diag.get('envelope_valid'),
        'outer_converged': conv_detail.get('outer_converged'),
        'qualification': (res.metadata or {}).get('qualification', {}),
        'residuals': res.residuals,
        'timings_s': (res.metadata or {}).get('timings_s', {}),
        'warnings': list(res.warnings or ()),
        'extrap_reasons': list(res.extrap_reasons or ()),
        'metadata': res.metadata,
    }
    return _json_safe(payload)


def _parse_design_cases(raw_cases: Any) -> list[DesignCase]:
    if not isinstance(raw_cases, (list, tuple)) or not raw_cases:
        raise ValueError('cases must be a non-empty list of DesignCase objects')
    cases: list[DesignCase] = []
    for idx, item in enumerate(raw_cases, start=1):
        if isinstance(item, DesignCase):
            cases.append(item)
            continue
        if not isinstance(item, Mapping):
            raise ValueError(f'cases[{idx - 1}] must be an object')
        cases.append(
            DesignCase(
                case=int(item.get('case', idx)),
                hot_fluid=str(item['hot_fluid']).strip().lower(),
                cold_fluid=str(item['cold_fluid']).strip().lower(),
                T_in_h=float(item['T_in_h']),
                P_in_h=float(item['P_in_h']),
                mdot_h=float(item['mdot_h']),
                T_in_c=float(item['T_in_c']),
                P_in_c=float(item['P_in_c']),
                mdot_c=float(item['mdot_c']),
                Q=None if item.get('Q') is None else float(item['Q']),
                dT=None if item.get('dT') is None else float(item['dT']),
                dPlim_h=float(item['dPlim_h']),
                dPlim_c=float(item['dPlim_c']),
            )
        )
    return cases


def _grid_tuple(raw: Any) -> tuple[int, int, int] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError('grid must be a 3-element integer list [Nx, Ny, Nz]')
    return (int(raw[0]), int(raw[1]), int(raw[2]))


def design_multi_fidelity(
    request: Mapping[str, Any],
    *,
    control: RunControl | None = None,
) -> dict[str, Any]:
    """Run L0 (1D analytic) -> L1 (3D coarse custom-port re-sizing) -> L2 (3D fine verify)."""
    if not isinstance(request, Mapping):
        raise TypeError('request must be a mapping')
    cases = _parse_design_cases(request.get('cases'))
    raw_cell = request.get('cell')
    cell = None
    if raw_cell is not None:
        if not isinstance(raw_cell, (list, tuple)) or len(raw_cell) != 3:
            raise ValueError('cell must be [topology, L_cell_mm, t_wall_mm]')
        cell = (str(raw_cell[0]), float(raw_cell[1]), float(raw_cell[2]))
    coarse = _grid_tuple(request.get('coarse_grid', list(DEFAULT_COARSE_SCREEN_GRID)))
    fine = _grid_tuple(request.get('fine_grid'))
    report = multi_fidelity_design(
        cases,
        port_template=request.get('port_template', 'full_open'),
        mode=str(request.get('mode', 'auto')),
        arrangement=str(request.get('arrangement', 'counter')),
        cell=cell,
        nodes=request.get('nodes'),
        top_k=int(request.get('top_k', 3)),
        coarse_grid=coarse,
        fine_grid=fine,
        port_wall_refine=request.get('port_wall_refine', False),
        resize_iterations=int(request.get('resize_iterations', 2)),
        fine_check=bool(request.get('fine_check', True)),
        max_fine_checks=None if request.get('max_fine_checks') is None else int(request['max_fine_checks']),
        df_mode=str(request.get('df_mode', 'cfd_smooth')),
        height=None if request.get('height') is None else float(request['height']),
        max_span_m=None if request.get('max_span_m') is None else float(request['max_span_m']),
        max_length_m=None if request.get('max_length_m') is None else float(request['max_length_m']),
        n_jobs=1 if request.get('n_jobs') is None else int(request['n_jobs']),
        control=control,
    )
    return _json_safe({'api_version': API_VERSION, **report})


def json_schemas() -> dict[str, Any]:
    """Return JSON Schema Draft 2020-12 definitions for all stable public endpoints."""
    fluid_enum = ['air', 'water', 'sco2', 'co2']
    tpms_enum = ['Gyroid', 'Diamond']
    fluid_schema = {
        'type': 'object',
        'properties': {
            'type': {'type': 'string', 'enum': fluid_enum},
            'u_mps': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Inlet velocity [m/s].'},
            'mass_flow_kg_s': {'type': ['number', 'null'], 'exclusiveMinimum': 0, 'description': 'Optional total mass flow [kg/s].'},
            'T_in_K': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Inlet temperature [K].'},
            'P_in_Pa': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Inlet absolute pressure [Pa].'},
        },
        'required': ['type', 'T_in_K', 'P_in_Pa'],
    }
    bc_schema = {
        'type': 'object',
        'properties': {
            'dir': {'type': 'integer', 'minimum': 0, 'maximum': 5, 'description': '0:+x, 1:-x, 2:+y, 3:-y, 4:+z, 5:-z.'},
            'in_ctr': {'type': 'number'},
            'in_w': {'type': 'number', 'description': '<= 0 selects a full-face port.'},
            'out_ctr': {'type': 'number'},
            'out_w': {'type': 'number', 'description': '<= 0 selects a full-face port.'},
            'in_z_ctr': {'type': ['number', 'null']},
            'in_z_w': {'type': ['number', 'null']},
            'out_z_ctr': {'type': ['number', 'null']},
            'out_z_w': {'type': ['number', 'null']},
        },
        'required': ['dir'],
    }
    simulate_request = {
        '$schema': _JSON_SCHEMA_DRAFT,
        'title': 'TM1SimulateRequest',
        'type': 'object',
        'properties': {
            'fluid_A': fluid_schema,
            'fluid_B': fluid_schema,
            'geometry': {
                'type': 'object',
                'properties': {
                    'tpms': {'type': 'string', 'enum': tpms_enum},
                    'L_dom_m': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Core X length [m].'},
                    'H_dom_m': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Core Y height [m].'},
                    'Lz_m': {'type': ['number', 'null'], 'exclusiveMinimum': 0, 'description': 'Core Z depth [m]; required for 3D.'},
                    'L_cell_mm': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'TPMS unit cell size [mm].'},
                    't_wall_mm': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'TPMS wall thickness [mm].'},
                    'k_s_W_mK': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Solid thermal conductivity [W/(m K)].'},
                    'delta_levelset': {'type': 'number', 'default': 0.0},
                },
                'required': ['tpms', 'L_dom_m', 'H_dom_m', 'L_cell_mm', 't_wall_mm', 'k_s_W_mK'],
            },
            'solver': {
                'type': 'object',
                'properties': {
                    'Nx': {'type': 'integer', 'minimum': 1},
                    'Ny': {'type': 'integer', 'minimum': 1},
                    'Nz': {'type': 'integer', 'minimum': 1, 'description': '1 for 2D, >= 2 for 3D.'},
                },
                'required': ['Nx', 'Ny', 'Nz'],
            },
            'bc_A': bc_schema,
            'bc_B': bc_schema,
            'df_mode': {'type': 'string', 'enum': ['cfd_smooth', 'experimental'], 'default': 'cfd_smooth'},
            'envelope_mode': {'type': 'string', 'enum': ['raise', 'warn'], 'default': 'raise'},
        },
        'required': ['fluid_A', 'fluid_B', 'geometry', 'solver', 'bc_A', 'bc_B'],
    }
    simulate_response = {
        '$schema': _JSON_SCHEMA_DRAFT,
        'title': 'TM1SimulateResponse',
        'type': 'object',
        'properties': {
            'api_version': {'type': 'string', 'const': API_VERSION},
            'ok': {'type': 'boolean'},
            'dimension': {'type': 'integer', 'enum': [2, 3]},
            'converged': {'type': 'boolean'},
            'Q_W': {'type': ['number', 'null']},
            'Q_unit': {'type': 'string', 'enum': ['W', 'W/m']},
            'dP_A_Pa': {'type': ['number', 'null']},
            'dP_B_Pa': {'type': ['number', 'null']},
            'T_out_A_K': {'type': ['number', 'null']},
            'T_out_B_K': {'type': ['number', 'null']},
            'qualification': {'type': 'object'},
            'residuals': {'type': 'object'},
            'timings_s': {'type': 'object'},
            'warnings': {'type': 'array', 'items': {'type': 'string'}},
            'extrap_reasons': {'type': 'array', 'items': {'type': 'string'}},
            'metadata': {'type': 'object'},
        },
        'required': ['api_version', 'ok', 'dimension', 'converged', 'Q_W', 'Q_unit', 'dP_A_Pa', 'dP_B_Pa'],
    }
    design_case_schema = {
        'type': 'object',
        'properties': {
            'case': {'type': 'integer', 'minimum': 1},
            'hot_fluid': {'type': 'string', 'enum': fluid_enum},
            'cold_fluid': {'type': 'string', 'enum': fluid_enum},
            'T_in_h': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Hot inlet temperature [K].'},
            'P_in_h': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Hot inlet pressure [Pa].'},
            'mdot_h': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Hot mass flow [kg/s].'},
            'T_in_c': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Cold inlet temperature [K].'},
            'P_in_c': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Cold inlet pressure [Pa].'},
            'mdot_c': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Cold mass flow [kg/s].'},
            'Q': {'type': ['number', 'null'], 'exclusiveMinimum': 0, 'description': 'Target heat duty [W].'},
            'dT': {'type': ['number', 'null'], 'exclusiveMinimum': 0, 'description': 'Target hot temperature drop [K].'},
            'dPlim_h': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Max hot relative pressure drop (dP/P_in).'},
            'dPlim_c': {'type': 'number', 'exclusiveMinimum': 0, 'description': 'Max cold relative pressure drop (dP/P_in).'},
        },
        'required': ['hot_fluid', 'cold_fluid', 'T_in_h', 'P_in_h', 'mdot_h', 'T_in_c', 'P_in_c', 'mdot_c', 'dPlim_h', 'dPlim_c'],
    }
    multi_fidelity_request = {
        '$schema': _JSON_SCHEMA_DRAFT,
        'title': 'TM1MultiFidelityDesignRequest',
        'type': 'object',
        'properties': {
            'cases': {'type': 'array', 'minItems': 1, 'items': design_case_schema},
            'port_template': {
                'oneOf': [
                    {'type': 'string', 'enum': ['full_open', 'shanghai_staggered']},
                    {'type': 'object', 'description': 'Custom partial_template dict with side_A/side_B port fractions.'},
                ],
                'default': 'full_open',
            },
            'mode': {'type': 'string', 'enum': ['auto', 'fixed'], 'default': 'auto'},
            'arrangement': {'type': 'string', 'enum': ['counter', 'cross'], 'default': 'counter'},
            'cell': {
                'type': ['array', 'null'],
                'minItems': 3,
                'maxItems': 3,
                'description': '[topology, L_cell_mm, t_wall_mm] when mode="fixed".',
            },
            'top_k': {'type': 'integer', 'minimum': 1, 'default': 3},
            'coarse_grid': {'type': 'array', 'items': {'type': 'integer', 'minimum': 2}, 'minItems': 3, 'maxItems': 3},
            'fine_grid': {'type': ['array', 'null'], 'items': {'type': 'integer', 'minimum': 2}, 'minItems': 3, 'maxItems': 3},
            'port_wall_refine': {'type': ['boolean', 'string'], 'default': False},
            'resize_iterations': {'type': 'integer', 'minimum': 0, 'default': 2},
            'fine_check': {'type': 'boolean', 'default': True},
            'df_mode': {'type': 'string', 'enum': ['cfd_smooth', 'experimental'], 'default': 'cfd_smooth'},
        },
        'required': ['cases'],
    }
    multi_fidelity_response = {
        '$schema': _JSON_SCHEMA_DRAFT,
        'title': 'TM1MultiFidelityDesignResponse',
        'type': 'object',
        'properties': {
            'api_version': {'type': 'string', 'const': API_VERSION},
            'format': {'type': 'string', 'const': MULTI_FIDELITY_FORMAT},
            'port_template': {'type': 'object'},
            'l0_total_candidates': {'type': 'integer'},
            'l0_feasible_shortlist': {'type': 'integer'},
            'l1_candidates': {'type': 'array', 'items': {'type': 'object'}},
            'verification_3d': {'type': ['object', 'null']},
            'timings_s': {'type': 'object'},
        },
        'required': ['api_version', 'format', 'port_template', 'l1_candidates', 'timings_s'],
    }
    return {
        'api_version': API_VERSION,
        'schema_version': SCHEMA_VERSION,
        'schemas': {
            'simulate_request': simulate_request,
            'simulate_response': simulate_response,
            'multi_fidelity_request': multi_fidelity_request,
            'multi_fidelity_response': multi_fidelity_response,
        },
    }


def _read_json_input(path: str | None) -> dict[str, Any]:
    raw = Path(path).read_text(encoding='utf-8') if path else sys.stdin.read()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError('JSON input root must be an object')
    return data


def cli_main(argv: list[str] | None = None) -> int:
    """Machine-readable JSON CLI entrypoint (`python -m tm1.api ...`)."""
    ap = argparse.ArgumentParser(
        prog='python -m tm1.api',
        description='Stateless JSON API for SJTU-TPMSHX-TM1 (schemas, validate, simulate, multi-fidelity).',
    )
    ap.add_argument('command', choices=('schemas', 'validate', 'simulate', 'multi-fidelity'))
    ap.add_argument('--input', '-i', dest='input_path', default=None, help='JSON input file (defaults to stdin).')
    args = ap.parse_args(argv)

    with redirect_stdout(sys.stderr):
        if args.command == 'schemas':
            out = json_schemas()
            exit_code = 0
        elif args.command == 'validate':
            out = validate_config(_read_json_input(args.input_path))
            exit_code = 0 if out['valid'] else 2
        elif args.command == 'simulate':
            out = simulate(_read_json_input(args.input_path))
            exit_code = 0 if out['ok'] else 2
        else:
            out = design_multi_fidelity(_read_json_input(args.input_path))
            exit_code = 0
    print(json.dumps(out, ensure_ascii=False, allow_nan=False))
    return exit_code


__all__ = [
    'API_VERSION',
    'SCHEMA_VERSION',
    'validate_config',
    'simulate',
    'design_multi_fidelity',
    'json_schemas',
    'cli_main',
]

if __name__ == '__main__':
    raise SystemExit(cli_main())
