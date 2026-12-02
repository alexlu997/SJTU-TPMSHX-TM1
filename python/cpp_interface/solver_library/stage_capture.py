"""Normalize detached 2D and 3D solver capture records in pure Python."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from tm1.run_control.run_warnings import RangeRecord, range_observations

ENERGY_NAMES = ('legacy_h_fou', 'temperature_fou', 'temperature_sou')
_STATE_DTYPES = (np.dtype('float64'), np.dtype('uint64'), np.dtype('int64'), np.dtype('uint8'))


def state_dict(state: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Validate and align a continuation state mapping before a native call."""
    if state is None:
        return None
    result: dict[str, Any] = {}
    for name, value in state.items():
        if not isinstance(name, str) or not name or '\0' in name:
            raise ValueError('native state field names must be nonempty strings without NUL')
        if not isinstance(value, str):
            if not isinstance(value, np.ndarray) or value.ndim != 1 or value.dtype not in _STATE_DTYPES:
                raise ValueError('native state arrays must have one dimension and an exact supported dtype')
            value = np.require(value, requirements=['C', 'A'])
        result[name] = value
    return result


def nu_observation(value: Mapping[str, Any], shape: Sequence[int], summary: Mapping[str, Any] | None) -> dict[str, Any]:
    """Build one portable sCO2 Nu observation record from detached scalars."""
    if not value['available']:
        return {}
    if summary is None:
        raise RuntimeError('native Nu observation omitted floor summary')
    return dict(
        stage='last local h_v coefficient evaluation (lagged temperature)',
        shape=list(shape),
        cells=value['cells'],
        floor_cells=value['floor_cells'],
        floor_fraction=summary['floor_fraction'],
        floor=summary['floor'],
        pre_floor_min=value['raw_min'],
        pre_floor_max=value['raw_max'],
        Re_min=value['re_min'],
        Re_max=value['re_max'],
        Pr_min=value['pr_min'],
        Pr_max=value['pr_max'],
        T_min_K=value['temperature_min'],
        T_max_K=value['temperature_max'],
        P_abs_Pa=value['pressure'],
    )


def closures(records: Sequence[tuple[dict[str, Any], int, str, str, str]]) -> tuple[list[dict[str, Any]], dict[tuple[Any, ...], RangeRecord]]:
    """Aggregate detached closure range observations by source key."""
    rows: list[dict[str, Any]] = []
    merged: dict[tuple[Any, ...], RangeRecord] = {}
    for row, source_count, label, quantity, unit in records:
        rows.append(row)
        source = (row['view'], row['model'], row['topology'])[:source_count]
        key: tuple[Any, ...] = (*source, row['shape'], (row['side'], row['stage'], row['layout']))
        record = RangeRecord(
            label, quantity, unit,
            row['bounds'], row['minimum'], row['maximum'],
            row['low'], row['high'], row['size'], row['nonfinite'],
        )
        previous = merged.get(key)
        merged[key] = record if previous is None else previous.merged(record)
    return rows, merged


def stage_closures(
    records: tuple[
        Sequence[tuple[dict[str, Any], int, str, str, str]],
        Sequence[tuple[dict[str, Any], int, str, str, str]],
    ],
) -> tuple[list[dict[str, Any]], dict[tuple[Any, ...], RangeRecord], list[dict[str, Any]]]:
    """Return closure observation rows, warning records, and final range summaries."""
    observations, last_ranges = records
    rows, warnings = closures(observations)
    _, last = closures(last_ranges)
    return rows, warnings, range_observations(last)


def stage_ledger(thermal: Mapping[str, Any], temperature: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Assemble the portable heat-balance ledger from detached stage arrays."""
    value = thermal.get('temperature', thermal.get('energy'))
    if value is None:
        return None
    phases = value['phases']
    out: dict[str, Any] = {k: value[k] for k in ('definition', 'power_units', 'physical_dimension')}
    out.update(
        physical_boundary_complete=bool(value['physical_boundary_complete']),
        prescribed_b_power=value['prescribed_b_power'].item(),
        solved={name: bool(phase['solved']) for name, phase in phases.items()},
    )
    for key in ('residual', 'source_integral', 'advective_out', 'diffusive_out'):
        out[key] = {
            name: (phase[key].item() if key == 'source_integral' else phase[key]) if phase['solved'] else None
            for name, phase in phases.items()
        }
    if temperature is not None:
        out.update(
            algorithm=temperature['algorithm'],
            cp_coefficients={
                side: None if cp is None else np.array(cp)
                for side, cp in zip('AB', temperature['cp'])
            },
        )
    return out


def copy_applicability(value: Mapping[str, Any], saved_inlet: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge detached native applicability evidence with saved host inlet rows."""
    if value.get('version') != 'applicability_evidence_v1' or len(value['inlet']) < len(saved_inlet):
        raise RuntimeError('native result lacks supported applicability evidence')

    def row(raw: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in raw.items() if raw['captured'] or k not in ('low', 'high', 'size', 'nonfinite')}

    inlet: list[dict[str, Any]] = []
    for item, raw in zip(saved_inlet, value['inlet']):
        merged = dict(item)
        if 'constraint' in raw:
            merged['constraint'] = raw['constraint']
        inlet.append(merged)
    for raw in value['inlet'][len(saved_inlet):]:
        inlet.append(row(raw))
    return dict(
        version=value['version'],
        inlet_recorded=bool(value['inlet_recorded']),
        inlet=inlet,
        final=[row(raw) for raw in value['final']],
        required=[dict(group=g, side=s, source=src) for g, s, src in value['required']],
    )


def _result_info(
    result: Mapping[str, Any],
    *,
    update_tol: float,
    coupled_energy_tol: float,
    equation_energy_tol: float,
    max_iterations: int,
    sweeps: int,
    omega: float,
    abi: int = 1,
) -> dict[str, Any]:
    """Format the common scalar audit returned by each complete true-h driver."""
    info: dict[str, Any] = dict(
        iterations=result['iterations'],
        converged=result['stop'] == 0,
        residual=result['residual'],
        enthalpy_mode=True,
        Q_A=result['q_a'],
        Q_B=result['q_b'],
        energy_imbalance_rel=result['energy_imbalance'],
        exit_reason=('converged', 'enthalpy_limited', 'iteration_limit', 'cancelled')[result['stop']],
        enthalpy_clip_counts=dict(total=list(result['total_clips']), last=list(result['last_clips'])),
        effective_settings=dict(
            update_tol=float(update_tol),
            coupled_energy_tol=coupled_energy_tol,
            equation_energy_tol=equation_energy_tol,
            max_iterations=max_iterations,
            sweeps=sweeps,
            omega=float(omega),
            sweep_kernel='cpp',
            energy_audit='cpp',
            thermal_driver='cpp',
            driver_abi=abi,
        ),
    )
    if result['audit_available']:
        audit = result['audit']
        info['coupled_energy_balance'] = dict(
            net=audit['net'],
            solid_abs_sum=audit['solid_abs_sum'],
            denominator=audit['denominator'],
            ratio=audit['coupled_ratio'],
        )
        if audit['fluid_equations_computed']:
            info['equation_energy_balance'] = dict(
                fluid_abs_sum=list(audit['fluid_abs_sum']),
                fluid_cell_max=list(audit['fluid_cell_max']),
                solid_abs_sum=audit['solid_abs_sum'],
                denominator=audit['denominator'],
                ratio=audit['equation_ratio'],
            )
    return info


def executed_energy_settings(info: dict[str, Any], actual: Mapping[str, Any], abi: int) -> None:
    """Record the executed thermal settings reported by the native stage."""
    if actual['available'] != 1 or actual['algorithm'] not in range(len(ENERGY_NAMES)):
        raise RuntimeError('native full driver omitted executed thermal settings')
    info['effective_settings'].update(
        update_tol=actual['update_tolerance'],
        coupled_energy_tol=actual['coupled_energy_tolerance'],
        equation_energy_tol=actual['equation_energy_tolerance'],
        max_iterations=actual['max_iterations'],
        sweeps=actual['sweeps'],
        omega=actual['omega'],
        energy_algorithm=ENERGY_NAMES[actual['algorithm']],
        require_enthalpy_update_on_temperature=bool(actual['require_enthalpy_update_on_temperature']),
        effective_settings_source='native_completed_thermal_call',
        driver_abi=abi,
    )
    if actual['algorithm']:
        info['effective_settings']['temperature_update_tol_K'] = actual['temperature_update_tolerance']


def full_enthalpy_info(result: Mapping[str, Any], actual: Mapping[str, Any], abi: int) -> dict[str, Any]:
    """Assemble the portable true-h summary from detached native records."""
    info = _result_info(
        result,
        update_tol=actual['update_tolerance'],
        coupled_energy_tol=actual['coupled_energy_tolerance'],
        equation_energy_tol=actual['equation_energy_tolerance'],
        max_iterations=actual['max_iterations'],
        sweeps=actual['sweeps'],
        omega=actual['omega'],
        abi=abi,
    )
    executed_energy_settings(info, actual, abi)
    return info


def energy_result_info(
    info: dict[str, Any],
    result: Mapping[str, Any],
    *,
    temperature_tol: float,
    abi: int,
    version: Any,
    state_update: str = 'HEOS_PT',
) -> dict[str, Any]:
    """Decode executed native identity independently of the requested option."""
    algorithm = result['algorithm']
    if algorithm not in range(len(ENERGY_NAMES)):
        raise RuntimeError('native energy returned an unknown algorithm')
    name = ENERGY_NAMES[algorithm]
    if name == 'legacy_h_fou' or result['has_temperature_update'] != 1:
        raise RuntimeError('native candidate energy omitted its executed state')
    if not np.isfinite(result['temperature_update']) or result['temperature_update'] < 0:
        raise RuntimeError('native energy returned an invalid temperature update')
    if not np.isfinite(result['picard_relaxation']) or not 0 < result['picard_relaxation'] <= 1:
        raise RuntimeError('native energy returned an invalid Picard relaxation')
    if type(version) is not int or version not in ((1,) if algorithm == 1 else (1, 2)):
        raise RuntimeError('native energy returned an unsupported algorithm version')
    info.update(
        energy_algorithm=name,
        energy_algorithm_version=version,
        temperature_update_K=result['temperature_update'],
    )
    info['effective_settings'].update(
        energy_algorithm=name,
        energy_algorithm_version=version,
        temperature_update_tol_K=float(temperature_tol),
        driver_abi=abi,
        picard_relaxation=result['picard_relaxation'],
        nonlinear_state_update=state_update,
        enthalpy_face_reconstruction='FOU' if algorithm == 1 else 'h_minmod_outlet_v1',
        solid_omega=info['effective_settings']['omega'] if algorithm == 1 else 1.,
    )
    return info
