"""Unit, B1/M1/B2/C1 negative, concurrency, load/export/record, and small-grid 3D tests for PR 4c."""
from __future__ import annotations

from copy import deepcopy
import csv
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from threading import Event

from openpyxl import load_workbook
import numpy as np
import pytest

from tm1.applications.optimization import optimization_job as job_mod
from tm1.applications.optimization import parametric_fine_check as pfc
from tm1.applications.optimization import parametric_optimizer as opt
from tm1.applications.optimization.pareto_io import export_pareto_data
from tm1.applications.records import read_record
from tm1.data_types.case_data import CaseData
from tm1.data_types.compute_config import (
    ComputeConfig,
    FluidConfig,
    GeometryConfig,
    SolverConfig,
    ZoneInputConfig,
)
from tm1.data_types.metric_spec import MetricSpec, full_metric_version
from tm1.data_types.performance_result import MetricValue, PerformanceResult
from tm1.file_io.case_io import save_case
from tm1.file_io.metrics_io import save_metrics
from tm1.postprocess.verification_policy import FINE_METRIC_TOL
from tm1.run_control.module_ports import RunControl


def _air_3d_config(*, Nx: int = 8, Ny: int = 6, Nz: int = 4, df_mode: str = 'cfd_smooth') -> ComputeConfig:
    base = ComputeConfig()
    return ComputeConfig(
        geometry=GeometryConfig(
            tpms='Gyroid', L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.5,
            L_cell_mm=7.0, t_wall_mm=0.6, k_s_W_mK=16.0, delta_levelset=0.0,
        ),
        fluid_A=FluidConfig(type='air', T_in_K=422.0, P_in_Pa=192362.0, u_mps=6.0),
        fluid_B=FluidConfig(type='air', T_in_K=322.0, P_in_Pa=101325.0, u_mps=6.0),
        solver=SolverConfig(Nx=Nx, Ny=Ny, Nz=Nz),
        flags=replace(base.flags, port_wall_refine=False),
        df_mode=df_mode,
    )


def _metric_record(name: str, value: float, unit: str) -> MetricValue:
    return MetricValue(
        value=float(value),
        spec=MetricSpec(name=name, unit=unit, definition_version=full_metric_version(name)),
        status='available',
    )


def _make_history_row(
    idx: int,
    *,
    U: float,
    R: float,
    mass: float = 100.0,
    vol: float = 0.25,
    formal: bool = False,
    exploration: bool = False,
    feasible: bool = True,
    status: str = 'completed',
    pvs: str | None = 'pending_fine_check',
) -> dict:
    return {
        'index': idx,
        'iteration': 0,
        'phase': 'initial',
        'x_decision': [1.0, 0.5, 0.5],
        'params': {'L_dom_m': 1.0, 'H_dom_m': 0.5, 'Lz_m': 0.5, 'L_cell_mm': 7.0, 't_wall_mm': 0.6},
        'directory': f'design_{idx:04d}',
        'status': status,
        'reason': None,
        'objectives': (
            {
                'objective_mode': 'pareto_q_dp',
                'U': float(U),
                'R': float(R),
                'heat_objective_unit': '1',
                'core_mass_kg': float(mass),
                'envelope_volume_m3': float(vol),
                'feasible': bool(feasible),
                'max_violation': 0.0 if feasible else 0.1,
                'governing_heat_condition': 'C1',
                'governing_dp_condition': 'C1',
                'governing_dp_side': 'A',
            }
            if status == 'completed'
            else None
        ),
        'constraint_checks': {'C1': {'Q_W': 70000.0, 'Q_hot_W': 70000.0, 'dP_A_Pa': 12000.0, 'dP_B_Pa': 8000.0, 'feasible': feasible}} if status == 'completed' else None,
        'feasible': feasible if status == 'completed' else None,
        'coarse_formal_eligible': formal if status == 'completed' else None,
        'coarse_exploration_eligible': exploration if status == 'completed' else None,
        'point_verification_status': pvs if status == 'completed' else None,
    }


def _make_fc_entry(
    idx: int,
    *,
    status: str,
    U: float,
    R: float,
    mass: float = 100.0,
    vol: float = 0.25,
    trigger: str = 'automatic',
    flip_reasons: list[str] | None = None,
    exceptions: list[str] | None = None,
    transfer_flags: list[str] | None = None,
    unapproved_rejects: list[str] | None = None,
) -> dict:
    is_formal = status == 'passed_formal'
    is_expl = status == 'passed_exploration'
    return {
        'design_index': idx,
        'trigger': trigger,
        'directory': f'fine_checks/design_{idx:04d}',
        'record_file': f'fine_checks/design_{idx:04d}/fine_check.json',
        'point_verification_status': status,
        'flip_reasons': list(flip_reasons or []),
        'comparison': {'max_rel_diff': 0.002, 'within_tolerance': not bool(flip_reasons)},
        'fine_summary': {
            'formal_eligible': is_formal,
            'exploration_eligible': is_expl,
            'design_eligible': is_formal,
            'research_admitted': is_formal or is_expl,
            'exceptions_used': list(exceptions if exceptions is not None else (['size_transfer'] if is_expl else [])),
            'transfer_flags': list(transfer_flags if transfer_flags is not None else (['A:size_transfer'] if is_expl else [])),
            'extrapolation_flags': [],
            'unapproved_rejects': list(unapproved_rejects or []),
        },
        'fine_objectives': {
            'U': float(U),
            'R': float(R),
            'core_mass_kg': float(mass),
            'envelope_volume_m3': float(vol),
            'feasible': is_formal or is_expl,
        },
    }


_PREPARED_CASE_CACHE: dict[tuple[str, float, float, str], CaseData] = {}


def _prepare_cached_case(cfg: ComputeConfig, ma: float, mb: float, case_id: str) -> CaseData:
    """Prepare a real production-format CaseData via prepare_fixed_mass_flow_case (cached for test speed)."""
    from tm1.preprocess.api import prepare_fixed_mass_flow_case

    key = (json.dumps(cfg.to_dict(), sort_keys=True), float(ma), float(mb), str(case_id))
    cached = _PREPARED_CASE_CACHE.get(key)
    if cached is not None:
        return cached
    case = prepare_fixed_mass_flow_case(
        cfg,
        mass_flow_A_kg_s=float(ma),
        mass_flow_B_kg_s=float(mb),
        case_id=case_id,
    )
    _PREPARED_CASE_CACHE[key] = case
    return case


def _write_fake_batch(
    batch_dir: Path,
    conds,
    *,
    metrics_fn,
    formal: bool = True,
    exploration: bool = False,
    transfer_flags: list[str] | None = None,
    extrap_flags: list[str] | None = None,
    unapproved_rejects: list[str] | None = None,
    low_re_share: dict[str, float] | None = None,
    low_re_limit: float | None = None,
    fail_stage: str | None = None,
    fail_kind: str | None = None,
    policy: dict | None = None,
    real_prepare: bool = True,
    water_margins: dict[str, dict[str, dict | None]] | None = None,
) -> dict:
    """Create a realistic condition_batch_v1 directory with batch-input.json, batch.json, and metrics.json."""
    _ = real_prepare
    batch_dir.mkdir(parents=True, exist_ok=True)
    pol = policy or {
        'allow_nu_re_extrapolation': False,
        'allow_low_re_corners': bool(low_re_share is not None),
        'max_low_re_heat_share': 1.0 if low_re_limit is None else float(low_re_limit),
        'allow_df_speed_admission': False,
        'allow_calibration_transfer': bool(transfer_flags),
    }
    batch_inputs = [
        {
            'condition_id': cid,
            'config': cfg.to_dict(),
            'mass_flow_A_kg_s': float(ma),
            'mass_flow_B_kg_s': float(mb),
        }
        for cid, cfg, ma, mb in conds
    ]
    (batch_dir / 'batch-input.json').write_text(json.dumps(batch_inputs, indent=2) + '\n', encoding='utf-8')

    rows = []
    summaries = {}
    any_failed = False
    for i, (cid, cfg, ma, mb) in enumerate(conds, 1):
        cdir = batch_dir / f'condition_{i:03d}'
        (cdir / 'run').mkdir(parents=True, exist_ok=True)
        m = metrics_fn(cid, cfg, ma, mb)
        q_hot = float(m.get('Q_hot', m['Q_cold']))
        q_cold = float(m['Q_cold'])
        dp_a = float(m['dP_A'])
        dp_b = float(m['dP_B'])
        t_a = float(m.get('T_out_A', 350.0))
        t_b = float(m.get('T_out_B', 380.0))

        t_flags = list(transfer_flags or [])
        e_flags = list(extrap_flags or [])
        u_rej = list(unapproved_rejects or [])
        ds = {
            'A': {
                'mode': cfg.df_mode,
                'campaign': 'shanghai-air-straight-3d-20260401-v2' if cfg.df_mode == 'experimental' else 'water-sco2-cfd-fixed-v2',
                'scope': 'HX-effective' if cfg.df_mode == 'experimental' else 'CFD-smooth-wall',
            },
            'B': {
                'mode': cfg.df_mode,
                'campaign': 'water-air-hx-7-6' if cfg.df_mode == 'experimental' else 'water-sco2-cfd-fixed-v2',
                'scope': 'HX-effective' if cfg.df_mode == 'experimental' else 'CFD-smooth-wall',
            },
        }
        df_app = {'A': dict(ds['A']), 'B': dict(ds['B'])}
        if t_flags:
            for fl in t_flags:
                side, _, key = fl.partition(':')
                if side in ('A', 'B') and key in ('size_transfer', 'port_transfer', 'geometry_extrapolation'):
                    df_app[side][key] = True

        admitted = bool(formal or exploration) and not u_rej and fail_stage is None
        exc_used = []
        transfer_adm = None
        if t_flags and pol['allow_calibration_transfer'] and not u_rej and fail_stage is None:
            exc_used.append('size_transfer')
            transfer_adm = {'passed': True, 'admitted_flags': list(t_flags), 'exceptions': ['size_transfer']}
        eff_low_re_cap = float(pol['max_low_re_heat_share'])
        eff_low_re_limit = eff_low_re_cap if low_re_limit is None else float(low_re_limit)
        cond_low_re_share = None
        if low_re_share is not None:
            if cid in low_re_share and isinstance(low_re_share[cid], dict):
                cond_low_re_share = low_re_share[cid]
            else:
                cond_low_re_share = low_re_share
        corner_adm = None
        outside_chk = None
        if cond_low_re_share is not None:
            ok_share = all(0.0 <= v <= eff_low_re_limit and v <= eff_low_re_cap for v in cond_low_re_share.values())
            side_b_fluid = cfg.fluid_B.type
            lo_b, hi_b = (400.0, 16000.0) if side_b_fluid == 'air' else (90.0, 51000.0)
            outside_chk = {
                'group': 'final',
                'side': 'B',
                'source': ['nu_raw', side_b_fluid, cfg.geometry.tpms],
                'quantity': 'Re',
                'unit': '-',
                'status': 'outside_limit',
                'constraint': 'parameter',
                'bounds': [lo_b, hi_b],
                'allowed_bounds': [0.9 * lo_b, 1.1 * hi_b],
                'minimum': [0.5 * lo_b, [0, 0, 0]],
                'maximum': [0.8 * hi_b, [0, 0, 0]],
            }
            corner_adm = {
                'passed': ok_share and bool(pol['allow_low_re_corners']),
                'max_heat_share': eff_low_re_limit,
                'sides': {s: {'heat_share': float(v)} for s, v in cond_low_re_share.items()},
                'outside_checks': [outside_chk],
                'reasons': [] if (ok_share and pol['allow_low_re_corners']) else ['low_re_heat_share_exceeded'],
            }
            if ok_share and pol['allow_low_re_corners']:
                exc_used.append('low_re_corners')

        ranges = []
        if cond_low_re_share is not None:
            side_b_fluid = cfg.fluid_B.type
            lo_b, hi_b = (400.0, 16000.0) if side_b_fluid == 'air' else (90.0, 51000.0)
            ranges.append({
                'group': 'final', 'side': 'B', 'source': ['nu_raw', side_b_fluid, cfg.geometry.tpms],
                'quantity': 'Re', 'unit': '-', 'status': 'outside_limit', 'extrapolated': True,
                'observed_min': 0.5 * lo_b, 'observed_max': 0.8 * hi_b,
                'allowed_min': 0.9 * lo_b, 'allowed_max': 1.1 * hi_b,
            })
        if 'high_re' in u_rej:
            ranges.append({
                'group': 'final', 'side': 'A', 'source': ['nu', 'air', 'Gyroid'],
                'quantity': 'Re', 'status': 'outside_limit', 'extrapolated': True,
            })

        design_reasons = []
        if not formal:
            if t_flags:
                design_reasons.append('calibration_transfer')
            if low_re_share is not None or 'high_re' in u_rej:
                design_reasons.append('applicability')
            if fail_stage is not None and not design_reasons:
                design_reasons.append(fail_kind or 'convergence')

        qual = {
            'definition': 'result_qualification_v1',
            'source_result_id': f'res-{i}',
            'execution': {'passed': True},
            'convergence': {'passed': fail_stage != 'solve' and fail_kind != 'not_converged'},
            'physical': {'passed': fail_stage not in ('solve', 'prepare') and fail_kind not in ('choked_flow', 'water_state', 'not_converged')},
            'applicability': {'passed': formal or (low_re_share is None and 'high_re' not in u_rej), 'checks': []},
            'metrics': {'passed': True},
            'full_solve': {'passed': True},
            'design': {
                'eligible': formal and fail_stage is None,
                'status': 'eligible' if (formal and fail_stage is None) else 'rejected',
                'reasons': design_reasons,
                'requirements': {
                    'execution': True,
                    'convergence': fail_stage != 'solve' and fail_kind != 'not_converged',
                    'physical': fail_stage not in ('solve', 'prepare') and fail_kind not in ('choked_flow', 'water_state', 'not_converged'),
                    'applicability': formal or (low_re_share is None and 'high_re' not in u_rej),
                    'metrics': True,
                    'model_scope': True,
                    'full_solve': True,
                    'calibration_transfer': not bool(t_flags),
                },
                'transfer_flags': list(t_flags),
                'speed_extrapolation_flags': [],
            },
            'optimization': {
                'passed': formal and fail_stage is None,
                'status': 'passed' if (formal and fail_stage is None) else 'failed',
                'reasons': design_reasons,
                'deferred': [],
                'transfer_flags': list(t_flags),
                'speed_extrapolation_flags': [],
            },
            'model_scope': {'passed': True},
        }
        claims = {
            'extrapolated': bool(ranges or e_flags),
            'ranges': ranges,
        }
        acceptance = {
            'passed': admitted,
            'strict_passed': formal and fail_stage is None,
            'low_re_corners': corner_adm,
            'calibration_transfer': transfer_adm,
            'nu_re_extrapolated': ('high_re' in u_rej) or bool(corner_adm and corner_adm.get('passed')),
            'extrapolation_checks': [deepcopy(outside_chk)] if (corner_adm and corner_adm.get('passed') and outside_chk is not None) else [],
        }
        field_meta = {
            'parameters': {
                'df_application': df_app,
                'df_mode': cfg.df_mode,
                'fluid_type_A': cfg.fluid_A.type,
                'fluid_type_B': cfg.fluid_B.type,
                'tpms_type': cfg.geometry.tpms,
            },
            'df_metadata': {},
        }
        elig = pfc.detect_transfer_and_extrapolation_flags(
            field_meta,
            qual,
            claims,
            acceptance,
            max_low_re_heat_share_cap=eff_low_re_cap,
            allow_low_re_within_margin=bool(pol['allow_low_re_corners']),
        )

        q_imbalance = abs(q_hot - q_cold) / max(abs(q_hot), abs(q_cold), 1e-30)
        perf = PerformanceResult(
            result_id=f'perf-{i}',
            source_result_id=f'res-{i}',
            metrics={
                'Q': _metric_record('Q', abs(q_hot), 'W'),
                'Q_A': _metric_record('Q_A', q_hot, 'W'),
                'Q_B': _metric_record('Q_B', -q_cold, 'W'),
                'dP_A': _metric_record('dP_A', dp_a, 'Pa'),
                'dP_B': _metric_record('dP_B', dp_b, 'Pa'),
                'T_out_A': _metric_record('T_out_A', t_a, 'K'),
                'T_out_B': _metric_record('T_out_B', t_b, 'K'),
                'energy_imbalance_rel': _metric_record('energy_imbalance_rel', q_imbalance, '1'),
            },
            qualification=qual,
        )
        case_rel = f'condition_{i:03d}/case.yaml'
        if fail_stage != 'prepare':
            case = _prepare_cached_case(cfg, float(ma), float(mb), f'batch:{cid}')
            save_case(case, batch_dir / case_rel)
        metrics_rel = f'condition_{i:03d}/run/metrics.json'
        if fail_stage is None or fail_stage == 'qualification':
            save_metrics(perf, batch_dir / metrics_rel)

        c_status = 'completed' if fail_stage is None else 'failed'
        if c_status == 'failed':
            any_failed = True
        wm_entry = (
            deepcopy(water_margins.get(cid))
            if isinstance(water_margins, dict) and cid in water_margins
            else {'A': None, 'B': None}
        )
        row = {
            'condition_id': cid,
            'directory': f'condition_{i:03d}',
            'case_id': f'batch:{cid}',
            'status': c_status,
            'stage': fail_stage or 'qualification',
            'reason': f'ValueError: {fail_kind or "failed"}' if c_status == 'failed' else None,
            'failure_kind': fail_kind if c_status == 'failed' else None,
            'case_file': case_rel if (batch_dir / case_rel).is_file() else None,
            'result_file': None,
            'metrics_file': metrics_rel if (batch_dir / metrics_rel).is_file() else None,
            'mass_flow_A_kg_s': float(ma),
            'mass_flow_B_kg_s': float(mb),
            'qualification': qual,
            'acceptance': acceptance,
            'claims': claims,
            'df_application': df_app,
            'df_metadata': {},
            'df_mode': cfg.df_mode,
            'eligibility': elig,
            'drag_sources': ds,
            'water_subcooling_margin': wm_entry,
        }
        rows.append(row)
        if c_status == 'completed':
            summaries[cid] = {
                'case_id': row['case_id'],
                'result_id': f'res-{i}',
                'result_file': batch_dir / f'condition_{i:03d}/run/results.h5',
                'performance': perf,
                'config_snapshot': cfg.to_dict(),
                'acceptance': acceptance,
                'qualification': qual,
                'claims': claims,
                'eligibility': elig,
                'drag_sources': ds,
                'water_subcooling_margin': wm_entry,
            }

    batch_doc = {
        'format': 'condition_batch_v1',
        'backend': 'cpp',
        'status': 'failed' if any_failed else 'completed',
        'reason': 'One or more conditions failed; no aggregate objectives' if any_failed else None,
        'conditions': rows,
        **pol,
    }
    (batch_dir / 'batch.json').write_text(json.dumps(batch_doc, indent=2) + '\n', encoding='utf-8')
    return {**batch_doc, 'summaries': summaries}


# ---------------------------------------------------------------------------
# 1. B1 / M1 negative tests (Plan section 3.1 & section 4 row PR 4c)
# ---------------------------------------------------------------------------


def test_b1_mixed_dominance_and_mutually_nondominated_tracks():
    """Mixed dominance (E dominates F) and mutually non-dominated F vs E never admit E to formal recommendations."""
    # Case A: E (idx 1: U=2.0, R=0.4) strictly dominates F (idx 0: U=1.2, R=0.7).
    rec_mixed = {
        'objective_mode': 'pareto_q_dp',
        'history': [
            _make_history_row(0, U=1.2, R=0.7, formal=True),
            _make_history_row(1, U=2.0, R=0.4, exploration=True),
        ],
        'fine_checks': {
            '0': _make_fc_entry(0, status='passed_formal', U=1.2, R=0.7),
            '1': _make_fc_entry(1, status='passed_exploration', U=2.0, R=0.4),
        },
    }
    out = pfc.compute_parametric_recommendations(rec_mixed)
    assert out['coarse_pareto_indices'] == [1]
    assert out['formal_coarse_pareto_indices'] == [0]
    assert out['recommendation_track'] == 'formal'
    assert out['recommended_indices'] == [0]
    assert out['verified_pareto_indices'] == [0]
    assert out['verification_coverage'] == 'complete'
    assert out['point_statuses'][1] == 'passed_exploration'

    # Case B: F (idx 0: U=1.2, R=0.6) and E (idx 1: U=1.5, R=0.8) do not dominate each other.
    rec_mut = {
        'objective_mode': 'pareto_q_dp',
        'history': [
            _make_history_row(0, U=1.2, R=0.6, formal=True),
            _make_history_row(1, U=1.5, R=0.8, exploration=True),
        ],
        'fine_checks': {
            '0': _make_fc_entry(0, status='passed_formal', U=1.2, R=0.6),
            '1': _make_fc_entry(1, status='passed_exploration', U=1.5, R=0.8),
        },
    }
    out_mut = pfc.compute_parametric_recommendations(rec_mut)
    assert out_mut['coarse_pareto_indices'] == [0, 1]
    assert out_mut['formal_coarse_pareto_indices'] == [0]
    assert out_mut['recommendation_track'] == 'formal'
    assert out_mut['recommended_indices'] == [0]
    assert out_mut['verified_pareto_indices'] == [0]
    assert out_mut['verification_coverage'] == 'complete'


def test_b1_m1_partly_checked_formal_and_exploration_first_then_formal():
    """Partly checked formal subset reports coverage='partial'; checking E before F blocks exploration recommendation."""
    # Partly checked formal subset: F = {0, 1, 2, 3}, only {0, 1} checked.
    rec_partial = {
        'objective_mode': 'pareto_q_dp',
        'history': [
            _make_history_row(0, U=1.1, R=0.5, formal=True),
            _make_history_row(1, U=1.4, R=0.7, formal=True),
            _make_history_row(2, U=1.6, R=0.9, formal=True),
            _make_history_row(3, U=1.05, R=0.8, formal=True),
        ],
        'fine_checks': {
            '0': _make_fc_entry(0, status='passed_formal', U=1.1, R=0.5),
            '1': _make_fc_entry(1, status='passed_formal', U=1.4, R=0.7),
        },
    }
    out_p = pfc.compute_parametric_recommendations(rec_partial)
    assert out_p['recommendation_track'] == 'formal'
    assert out_p['verification_coverage'] == 'partial'
    assert out_p['verified_pareto_indices'] == [0, 1]
    assert out_p['recommended_indices'] == [0, 1]
    assert out_p['verified_pareto_scope'] == 'checked_subset_only'

    # Exploration checked first while formal is still pending -> NEVER recommend exploration!
    rec_step1 = {
        'objective_mode': 'pareto_q_dp',
        'history': [
            _make_history_row(0, U=1.2, R=0.6, formal=True),
            _make_history_row(1, U=1.8, R=0.4, exploration=True),
        ],
        'fine_checks': {
            '1': _make_fc_entry(1, status='passed_exploration', U=1.8, R=0.4, trigger='on_demand'),
        },
    }
    out_s1 = pfc.compute_parametric_recommendations(rec_step1)
    assert out_s1['recommendation_track'] == 'not_final_checked'
    assert out_s1['verification_coverage'] == 'partial'
    assert out_s1['recommended_indices'] == []
    assert out_s1['verified_pareto_indices'] == []
    assert out_s1['point_statuses'][1] == 'passed_exploration'

    # Now check formal -> recommend formal ONLY!
    rec_step2 = deepcopy(rec_step1)
    rec_step2['fine_checks']['0'] = _make_fc_entry(0, status='passed_formal', U=1.2, R=0.6, trigger='on_demand')
    out_s2 = pfc.compute_parametric_recommendations(rec_step2)
    assert out_s2['recommendation_track'] == 'formal'
    assert out_s2['verification_coverage'] == 'complete'
    assert out_s2['recommended_indices'] == [0]
    assert out_s2['verified_pareto_indices'] == [0]
    assert out_s2['point_statuses'][1] == 'passed_exploration'


def test_b1_new_point_dominates_old_checked_point():
    """Unchecked dominating point stays out of recommended_indices until verified, then replaces old point."""
    # Step 1: point 0 checked (passed_formal); new point 1 dominates 0 on coarse but is still pending.
    rec1 = {
        'objective_mode': 'pareto_q_dp',
        'history': [
            _make_history_row(0, U=1.2, R=0.7, formal=True),
            _make_history_row(1, U=1.5, R=0.5, formal=True),
        ],
        'fine_checks': {
            '0': _make_fc_entry(0, status='passed_formal', U=1.2, R=0.7),
        },
    }
    out1 = pfc.compute_parametric_recommendations(rec1)
    assert out1['formal_coarse_pareto_indices'] == [1]
    assert out1['recommended_indices'] == [0]
    assert out1['verified_pareto_indices'] == [0]
    assert out1['verification_coverage'] == 'partial'
    assert out1['recommendation_track'] == 'formal'

    # Step 2: point 1 is checked and dominates 0 on fine -> recommended_indices switches to [1].
    rec2 = deepcopy(rec1)
    rec2['fine_checks']['1'] = _make_fc_entry(1, status='passed_formal', U=1.5, R=0.5)
    out2 = pfc.compute_parametric_recommendations(rec2)
    assert out2['recommended_indices'] == [1]
    assert out2['verified_pareto_indices'] == [1]
    assert out2['verification_coverage'] == 'complete'
    assert out2['point_statuses'][0] == 'passed_formal'
    assert out2['point_statuses'][1] == 'passed_formal'


def test_representative_selection_dedupe_zero_span_ties_and_single_objective():
    """Verify deterministic representative selection handles identical (U,R), zero span, ties, and A2/A1."""
    # Duplicate (U, R) pairs broken by (m, V, index); zero U span across remaining points.
    history = [
        _make_history_row(0, U=1.2, R=0.5, mass=120.0, vol=0.25, formal=True),
        _make_history_row(1, U=1.2, R=0.5, mass=90.0, vol=0.25, formal=True),   # wins dedupe over 0 (lower mass)
        _make_history_row(2, U=1.2, R=0.6, mass=80.0, vol=0.20, formal=True),   # dominated by 1
    ]
    assert pfc.select_representative_points(history, [0, 1, 2], objective_mode='pareto_q_dp', k_target=3) == [1]

    # 5-point front selects [lowest_R, highest_U, nearest_ideal].
    front5 = [
        _make_history_row(0, U=1.0, R=0.4, formal=True),   # lowest R
        _make_history_row(1, U=1.3, R=0.45, formal=True),
        _make_history_row(2, U=1.6, R=0.52, formal=True),  # closest to ideal (2.0, 0.4)
        _make_history_row(3, U=1.8, R=0.75, formal=True),
        _make_history_row(4, U=2.0, R=0.95, formal=True),  # highest U
    ]
    reps = pfc.select_representative_points(front5, [0, 1, 2, 3, 4], objective_mode='pareto_q_dp', k_target=3)
    assert reps == [0, 4, 2]

    # Single-objective min_mass and min_volume pick minimum with deterministic tie-breaking.
    a2_rows = [
        _make_history_row(0, U=1.2, R=0.6, mass=110.0, vol=0.20, formal=True),
        _make_history_row(1, U=1.1, R=0.7, mass=95.0, vol=0.30, formal=True),
        _make_history_row(2, U=1.3, R=0.5, mass=95.0, vol=0.25, formal=True),
    ]
    assert pfc.select_representative_points(a2_rows, [0, 1, 2], objective_mode='min_mass', k_target=3) == [2, 1]
    assert pfc.select_representative_points(a2_rows, [0, 1, 2], objective_mode='min_volume', k_target=3) == [0]


def test_coverage_three_exclusive_states_with_empty_formal_pool():
    """Verify M1 fix: empty formal pool + partially/fully checked exploration pool gives partial/complete."""
    rec_none = {
        'objective_mode': 'pareto_q_dp',
        'history': [
            _make_history_row(0, U=1.2, R=0.6, exploration=True),
            _make_history_row(1, U=1.4, R=0.8, exploration=True),
        ],
        'fine_checks': {},
    }
    assert pfc.compute_parametric_recommendations(rec_none, fine_check_enabled=True)['verification_coverage'] == 'none'
    assert pfc.compute_parametric_recommendations(rec_none, fine_check_enabled=False)['recommendation_track'] == 'pending_fine_check'

    rec_partial = deepcopy(rec_none)
    rec_partial['fine_checks']['0'] = _make_fc_entry(0, status='passed_exploration', U=1.2, R=0.6)
    out_p = pfc.compute_parametric_recommendations(rec_partial)
    assert out_p['verification_coverage'] == 'partial'
    assert out_p['recommendation_track'] == 'exploration'
    assert out_p['recommended_indices'] == [0]

    rec_complete = deepcopy(rec_partial)
    rec_complete['fine_checks']['1'] = _make_fc_entry(1, status='flipped', U=1.4, R=0.8, flip_reasons=['fine_grid_diff_exceeds_1pct'])
    out_c = pfc.compute_parametric_recommendations(rec_complete)
    assert out_c['verification_coverage'] == 'complete'
    assert out_c['recommendation_track'] == 'exploration'
    assert out_c['recommended_indices'] == [0]


# ---------------------------------------------------------------------------
# 2. Automatic flip re-ranking, B2/C1 negatives, missing/corrupt/concurrent tamper
# ---------------------------------------------------------------------------


def _build_synthetic_study(
    study_dir: Path,
    *,
    df_mode: str = 'cfd_smooth',
    n_designs: int = 5,
    coarse_specs: dict[int, dict] | None = None,
    variables: tuple[str, ...] = ('L_dom_m', 'H_dom_m', 'Lz_m'),
    bounds: tuple[tuple[float, float], ...] = ((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
    objective_mode: str = 'pareto_q_dp',
    port_template: str | dict = 'full_open',
    base_cfg: ComputeConfig | None = None,
    conds: list | None = None,
    allow_low_re_corners: bool = False,
    max_low_re_heat_share: float = 1.0,
    allow_calibration_transfer: bool | None = None,
    fine_check_cfg: dict | None = None,
    M_max_kg: float | None = None,
    monkeypatch=None,
) -> dict:
    """Create a complete synthetic optimization_parametric_v1 study on disk with realistic batch files."""
    cfg = base_cfg if base_cfg is not None else _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode=df_mode)
    use_conds = conds if conds is not None else [('C1', cfg, 0.877528, 1.211560)]
    limits = {cid: {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0} for cid, *_ in use_conds}
    specs = coarse_specs or {}

    def fake_eval(
        conditions, *, output_dir, baseline=None, control=RunControl(), workers=None,
        on_update=None, pause_check=None, allow_nu_re_extrapolation=False, resume_saved=False,
        allow_low_re_corners=False, max_low_re_heat_share=0.05,
        allow_df_speed_admission=False, allow_calibration_transfer=False,
        mid_solve_checkpoint=True,
        low_re_eligibility_cap=0.05, include_low_re_margin=False,
        collect_water_subcooling_margin=False,
    ):
        root = Path(output_dir)
        idx = int(root.name.removeprefix('design_'))
        sp = specs.get(idx, {})
        q_cold = sp.get('Q_cold', 60000.0 + 3000.0 * idx)
        dp_a = sp.get('dP_A', 12000.0 + 1000.0 * idx)
        dp_b = sp.get('dP_B', 8000.0)
        return _write_fake_batch(
            root,
            conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_cold': q_cold, 'Q_hot': q_cold, 'dP_A': dp_a, 'dP_B': dp_b},
            formal=sp.get('formal', df_mode == 'cfd_smooth'),
            exploration=sp.get('exploration', df_mode == 'experimental'),
            transfer_flags=sp.get('transfer_flags', ['A:size_transfer'] if df_mode == 'experimental' else []),
            unapproved_rejects=sp.get('unapproved_rejects', []),
            low_re_share=sp.get('low_re_share'),
            fail_stage=sp.get('fail_stage'),
            fail_kind=sp.get('fail_kind'),
            policy={
                'allow_nu_re_extrapolation': allow_nu_re_extrapolation,
                'allow_low_re_corners': allow_low_re_corners,
                'max_low_re_heat_share': max_low_re_heat_share,
                'allow_df_speed_admission': allow_df_speed_admission,
                'allow_calibration_transfer': allow_calibration_transfer,
            },
            water_margins=sp.get('water_margins'),
        )

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', fake_eval)
    req: dict = {'objective_mode': objective_mode, 'conditions': limits}
    if M_max_kg is not None:
        req['M_max_kg'] = M_max_kg
    return opt.run_parametric_optimization(
        use_conds,
        output_dir=study_dir,
        variables=variables,
        bounds=bounds,
        port_template=port_template,
        parametric_requirements=req,
        method='sobol',
        n_init=n_designs,
        n_iter=0,
        seed=7,
        allow_low_re_corners=allow_low_re_corners,
        max_low_re_heat_share=max_low_re_heat_share,
        allow_calibration_transfer=allow_calibration_transfer,
        fine_check=fine_check_cfg,
        workers=1,
    )


def test_all_checked_points_flipped_rerank_and_fallback_to_exploration(tmp_path, monkeypatch):
    """All formal points flip -> re-rank through remaining F, then switch budget to E when F is exhausted."""
    # Designs 0, 1, 2 in F (0, 1 on coarse front; 2 dominated by 0); design 3 in E.
    coarse_specs = {
        0: {'Q_cold': 75000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
        1: {'Q_cold': 85000.0, 'dP_A': 16000.0, 'formal': True, 'exploration': False},
        2: {'Q_cold': 70000.0, 'dP_A': 14000.0, 'formal': True, 'exploration': False},  # dominated by 0
        3: {'Q_cold': 90000.0, 'dP_A': 10000.0, 'formal': False, 'exploration': True, 'transfer_flags': ['A:size_transfer']},
    }
    study_dir = tmp_path / 'flip_study'
    _build_synthetic_study(
        study_dir, df_mode='cfd_smooth', n_designs=4, coarse_specs=coarse_specs,
        allow_calibration_transfer=True, monkeypatch=monkeypatch,
    )

    checked_order = []

    def fake_fine_batch(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_coarse_rnd = out_p.name.startswith('.staging_coarse_')
        assert kwargs.get('mid_solve_checkpoint', True) is (not is_coarse_rnd)
        assert kwargs.get('allow_nu_re_extrapolation', False) is False
        assert kwargs.get('max_low_re_heat_share') == 1.0
        assert kwargs.get('low_re_eligibility_cap') == 1.0
        assert kwargs.get('include_low_re_margin') is False
        # Infer design index from staging dir name `.staging_design_XXXX_<token>` / `.staging_coarse_XXXX_<token>`.
        idx = int(out_p.name.split('_')[2])
        sp = coarse_specs[idx]
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        if is_coarse_rnd:
            return _write_fake_batch(
                out_p, conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
                formal=sp['formal'], exploration=sp['exploration'],
                transfer_flags=sp.get('transfer_flags', []),
                policy=pol,
            )
        checked_order.append(idx)
        if idx == 0:
            # B2 two-side heat flip: Q_A 0.5% vs -Q_B 1.2% -> flipped!
            return _write_fake_batch(
                out_p, conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'] * 1.005, 'Q_cold': sp['Q_cold'] * 1.012, 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
                formal=True, policy=pol,
            )
        if idx == 1:
            # Physical failure on fine grid (not_converged) -> fine_failed_physical, consumes 1 budget slot.
            return _write_fake_batch(
                out_p, conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
                formal=False, fail_stage='solve', fail_kind='not_converged',
                policy=pol,
            )
        if idx == 2:
            # Admission flip (low-Re > 5% on converged fine solve) -> flipped!
            return _write_fake_batch(
                out_p, conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
                formal=False, fail_stage='qualification', fail_kind='applicability',
                low_re_share={'A': 0.0, 'B': 0.0555},
                policy=pol,
            )
        # Design 3 (exploration) passes fine check!
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'] * 1.001, 'Q_cold': sp['Q_cold'] * 1.001, 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=False, exploration=True, transfer_flags=['A:size_transfer'],
            policy=pol,
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', fake_fine_batch)
    out_dir = tmp_path / 'flip_out'
    # Record source bytes before read-only fine check.
    src_bytes = {
        p.relative_to(study_dir).as_posix(): p.read_bytes()
        for p in study_dir.rglob('*') if p.is_file()
    }
    report = pfc.run_automatic_fine_checks(study_dir, output_dir=out_dir, workers=1)

    # Source study was opened strictly read-only (zero modified or added files).
    after_bytes = {
        p.relative_to(study_dir).as_posix(): p.read_bytes()
        for p in study_dir.rglob('*') if p.is_file()
    }
    assert after_bytes == src_bytes

    # Order: design 0 (lowest R on formal front [0, 1]) flips -> immediately removed from F,
    # promoting design 2 (R=14k < design 1 R=16k) into P(F \ {0}) = {2, 1}, so re-ranking checks 2 next,
    # then 1 (fine_failed_physical), then falls back to exploration front [3].
    assert checked_order == [0, 2, 1, 3]
    assert report['history'][0]['point_verification_status'] == 'flipped'
    assert report['history'][1]['point_verification_status'] == 'fine_failed_physical'
    assert report['history'][2]['point_verification_status'] == 'flipped'
    assert report['history'][3]['point_verification_status'] == 'passed_exploration'
    assert report['recommendation_track'] == 'exploration'
    assert report['verification_coverage'] == 'complete'
    assert report['recommended_indices'] == [3]
    assert report['verified_pareto_indices'] == [3]


def test_b2_c1_negatives_transfer_never_formal_high_re_rejected_and_fine_off(tmp_path, monkeypatch):
    """P-3 transfer never gets formal; high Re never gets exploration; fine_check.enabled=False marks all pending."""
    # 1. Fine checks off marks all as pending.
    off_dir = tmp_path / 'fine_off'
    rep_off = _build_synthetic_study(
        off_dir, n_designs=2, fine_check_cfg={'enabled': False}, monkeypatch=monkeypatch,
    )
    assert rep_off['verification_coverage'] == 'none'
    assert rep_off['recommendation_track'] == 'pending_fine_check'
    assert rep_off['recommended_indices'] == []
    assert rep_off['verified_pareto_indices'] == []
    assert all(r['point_verification_status'] == 'pending_fine_check' for r in rep_off['history'])

    # 2. P-3 in-window transfer can NEVER be promoted to formal (even if tampered).
    rec_transfer = {
        'objective_mode': 'pareto_q_dp',
        'history': [_make_history_row(0, U=1.2, R=0.6, formal=True)],
        'fine_checks': {
            '0': _make_fc_entry(
                0, status='passed_formal', U=1.2, R=0.6,
                transfer_flags=['A:size_transfer'], exceptions=['size_transfer'],
            ),
        },
    }
    with pytest.raises(pfc.FineCheckEvidenceError, match='passed_formal contradicts'):
        pfc.compute_parametric_recommendations(rec_transfer)

    # 3. High Re out of range gets NOT even exploration.
    rec_high_re = {
        'objective_mode': 'pareto_q_dp',
        'history': [_make_history_row(0, U=1.2, R=0.6, exploration=True)],
        'fine_checks': {
            '0': _make_fc_entry(
                0, status='passed_exploration', U=1.2, R=0.6,
                unapproved_rejects=['unapproved_nu_re_extrapolation'],
            ),
        },
    }
    with pytest.raises(pfc.FineCheckEvidenceError, match='passed_exploration contradicts'):
        pfc.compute_parametric_recommendations(rec_high_re)

    # 4. Out-of-range low-Re (> 1.0), policy mismatch, and allow_nu_re_extrapolation=True rejected.
    with pytest.raises(ValueError, match='fine_metric_tol'):
        pfc.normalize_fine_check_config({'enabled': True, 'fine_metric_tol': 0.02})
    bad_dir = tmp_path / 'bad_policy'
    _build_synthetic_study(bad_dir, n_designs=2, monkeypatch=monkeypatch)
    inp = json.loads((bad_dir / 'optimization-input.json').read_text(encoding='utf-8'))
    inp['max_low_re_heat_share'] = 1.05
    inp['parametric_space']['max_low_re_heat_share'] = 1.05
    (bad_dir / 'optimization-input.json').write_text(json.dumps(inp, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='fraction from 0 to 1'):
        pfc.verify_parametric_design(bad_dir, 0, workers=1)

    # Top-level vs parametric_space policy conflict rejected.
    inp['max_low_re_heat_share'] = 0.05
    inp['parametric_space']['max_low_re_heat_share'] = 1.0
    (bad_dir / 'optimization-input.json').write_text(json.dumps(inp, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='conflicts with parametric_space'):
        pfc.verify_parametric_design(bad_dir, 0, workers=1)

    # allow_nu_re_extrapolation=True rejected.
    inp['max_low_re_heat_share'] = 1.0
    inp['allow_nu_re_extrapolation'] = True
    (bad_dir / 'optimization-input.json').write_text(json.dumps(inp, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='allow_nu_re_extrapolation'):
        pfc.verify_parametric_design(bad_dir, 0, workers=1)


def test_missing_corrupt_and_concurrent_tamper_evidence_abort(tmp_path, monkeypatch):
    """Missing fine evidence, corrupt JSON/SHA-256, and concurrent tamper all raise FineCheckEvidenceError."""
    study_dir = tmp_path / 'tamper_study'
    _build_synthetic_study(study_dir, n_designs=2, monkeypatch=monkeypatch)

    def ok_fine(conditions, *, output_dir, **kwargs):
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_fine)
    rep = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep['recommended_indices'] == [0]

    # 1. Missing fine_check.json -> FineCheckEvidenceError.
    fc0_dir = study_dir / rep['fine_checks']['0']['directory']
    fc_file = fc0_dir / 'fine_check.json'
    orig_bytes = fc_file.read_bytes()
    fc_file.unlink()
    with pytest.raises(pfc.FineCheckEvidenceError, match='missing fine-grid evidence'):
        pfc.audit_fine_check_evidence(study_dir, rep, strict=True)
    fc_file.write_bytes(orig_bytes)

    # 2. Corrupt fine_check.json (SHA-256 mismatch) -> FineCheckEvidenceError.
    fc_file.write_text('{corrupt', encoding='utf-8')
    with pytest.raises(pfc.FineCheckEvidenceError, match='SHA-256 mismatch'):
        pfc.audit_fine_check_evidence(study_dir, rep, strict=True)
    fc_file.write_bytes(orig_bytes)

    # 3. Missing metrics.json inside fine batch -> FineCheckEvidenceError.
    m_file = fc0_dir / 'condition_001/run/metrics.json'
    m_bytes = m_file.read_bytes()
    m_file.unlink()
    with pytest.raises(pfc.FineCheckEvidenceError, match='missing metrics file'):
        pfc.audit_fine_check_evidence(study_dir, rep, strict=True)
    m_file.write_bytes(m_bytes)

    # 4. Concurrent tamper during solve before commit -> aborts and leaves optimization.json untouched.
    before_opt = (study_dir / 'optimization.json').read_text(encoding='utf-8')

    def tamper_during_solve(conditions, *, output_dir, **kwargs):
        out = ok_fine(conditions, output_dir=output_dir, **kwargs)
        # Simulate external tampering with coarse history while fine solve is running.
        doc = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
        doc['history'][0]['params']['L_dom_m'] = 99.0
        (study_dir / 'optimization.json').write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        return out

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', tamper_during_solve)
    with pytest.raises(pfc.FineCheckEvidenceError, match='concurrent tamper'):
        pfc.verify_parametric_design(study_dir, 1, workers=1)
    assert not list((study_dir / 'fine_checks').glob('design_0001*'))
    assert not list((study_dir / 'fine_checks').glob('.staging_*'))
    # Restore optimization.json for sanity check.
    (study_dir / 'optimization.json').write_text(before_opt, encoding='utf-8')


def test_late_result_cannot_overwrite_newer_recommendation_and_cancel_leaves_clean_state(tmp_path, monkeypatch):
    """Late revision fails with StaleRecommendationError; concurrent exploration merge keeps formal; cancel cleans staging."""
    coarse_specs = {
        0: {'Q_cold': 65000.0, 'dP_A': 14000.0, 'formal': True, 'exploration': False},
        1: {'Q_cold': 85000.0, 'dP_A': 10000.0, 'formal': False, 'exploration': True, 'transfer_flags': ['A:size_transfer']},
    }
    study_dir = tmp_path / 'race_study'
    _build_synthetic_study(
        study_dir, n_designs=2, coarse_specs=coarse_specs,
        allow_calibration_transfer=True, monkeypatch=monkeypatch,
    )

    def make_fine(idx):
        sp = coarse_specs[idx]

        def _fn(conditions, *, output_dir, **kwargs):
            return _write_fake_batch(
                Path(output_dir), conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
                formal=sp['formal'], exploration=sp['exploration'],
                transfer_flags=sp.get('transfer_flags', []),
                policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
            )
        return _fn

    # 1. Job A starts checking exploration design 1 at expected_revision=0, while Job B commits formal design 0 first!
    def racing_exploration(conditions, *, output_dir, **kwargs):
        out = make_fine(1)(conditions, output_dir=output_dir, **kwargs)
        # Job B completes and commits formal design 0 while Job A was solving.
        monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', make_fine(0))
        pfc.verify_parametric_design(study_dir, 0, expected_revision=0, workers=1)
        return out

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', racing_exploration)
    with pytest.raises(pfc.StaleRecommendationError, match='expected revision 0'):
        pfc.verify_parametric_design(study_dir, 1, expected_revision=0, workers=1)

    saved_after_stale = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
    assert saved_after_stale['recommendation_revision'] == 1
    assert saved_after_stale['recommendation_track'] == 'formal'
    assert saved_after_stale['recommended_indices'] == [0]
    assert '1' not in saved_after_stale['fine_checks']

    # 2. Duplicate late check on design 0 (without expected_revision) also raises StaleRecommendationError.
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', make_fine(0))
    with pytest.raises(pfc.StaleRecommendationError, match='already has a committed fine check'):
        pfc.verify_parametric_design(study_dir, 0, workers=1)

    # 3. Cancel mid-solve via worker route leaves study untouched and cleans staging dir.
    cancel_ev = Event()

    def cancelling_fine(conditions, *, output_dir, control=RunControl(), **kwargs):
        cancel_ev.set()
        control.check_cancelled()
        raise AssertionError('unreachable')

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', cancelling_fine)

    class _Ctx:
        cli = False
        job_directory = None
        control = RunControl(cancel_check=cancel_ev.is_set)
        output_directory = None
        cause = None

        @staticmethod
        def pause_check():
            return False

        @staticmethod
        def emit(kind, data):
            pass

    outcome = job_mod.fine_check(
        {'study_dir': str(study_dir), 'mode': 'single', 'design_index': 1, 'workers': 1},
        _Ctx(),
    )
    assert outcome['state'] == 'cancelled'
    assert not list((study_dir / 'fine_checks').glob('.staging_*'))
    assert json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))['recommendation_revision'] == 1

    # 4. Now commit design 1 (exploration) cleanly after formal design 0 -> formal recommendation stays intact!
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', make_fine(1))
    ctx_ok = _Ctx()
    ctx_ok.control = RunControl()
    out_ok = job_mod.fine_check(
        {'study_dir': str(study_dir), 'mode': 'single', 'design_index': 1, 'workers': 1},
        ctx_ok,
    )
    assert out_ok['state'] == 'completed'
    assert out_ok['summary'] == {}
    saved_final = json.loads(Path(out_ok['outputs']['report']).read_text(encoding='utf-8'))
    assert saved_final['recommendation_track'] == 'formal'
    assert saved_final['recommended_indices'] == [0]
    assert saved_final['fine_checks']['1']['point_verification_status'] == 'passed_exploration'
    assert saved_final['verification_coverage'] == 'complete'


# ---------------------------------------------------------------------------
# 3. Real small-grid 3D end-to-end: auto + on-demand + load_design + export + records
# ---------------------------------------------------------------------------


def _test_run_control() -> RunControl:
    lib = os.environ.get('TPMSHX_NATIVE_SOLVER_EXTENSION') or None
    tables = os.environ.get('TPMSHX_NATIVE_TABLE_DIRECTORY') or None
    return RunControl(native_library=lib, native_table_directory=tables, cpu_threads=1)


def test_real_small_grid_3d_auto_ondemand_load_export_and_records(tmp_path):
    """End-to-end real 3D small-grid test covering auto fine check, on-demand worker job, load_design, pareto_io, and records."""
    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 40000.0, 'dP_A_max_Pa': 50000.0, 'dP_B_max_Pa': 30000.0}}
    study_dir = tmp_path / 'small_3d_pr4c'

    # Run coarse + automatic fine check (k_fine=1, n_init=3 so at least one point remains pending for on-demand).
    report = opt.run_parametric_optimization(
        conds,
        output_dir=study_dir,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open',
        arrangement='cross',
        method='sobol',
        n_init=3,
        n_iter=0,
        seed=7,
        fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0, 'fine_metric_tol': FINE_METRIC_TOL},
        control=_test_run_control(),
        workers=1,
    )
    assert report['status'] == 'completed'
    assert report['recommendation_revision'] == 1
    assert len(report['fine_checks']) == 1
    assert report['verification_coverage'] == 'partial'

    # Find an unchecked design for on-demand worker job, or run into a new directory.
    pending = [r['index'] for r in report['history'] if r['point_verification_status'] == 'pending_fine_check']
    assert pending, 'expected at least one pending design when k_fine=1 and n_init=2'
    ondemand_idx = pending[0]

    class _Ctx:
        cli = False
        job_directory = None
        control = _test_run_control()
        output_directory = None
        cause = None

        @staticmethod
        def pause_check():
            return False

        @staticmethod
        def emit(kind, data):
            pass

    od_dir = tmp_path / 'small_3d_ondemand'
    od_out = job_mod.fine_check(
        {
            'study_dir': str(study_dir),
            'mode': 'single',
            'design_index': ondemand_idx,
            'output_dir': str(od_dir),
            'workers': 1,
        },
        _Ctx(),
    )
    assert od_out['state'] == 'completed', od_out
    assert Path(od_out['outputs']['report']).is_file()
    assert Path(od_out['outputs']['fine_check']).is_file()

    final_report = json.loads((od_dir / 'optimization.json').read_text(encoding='utf-8'))
    assert final_report['verification_coverage'] == 'partial'
    assert len(final_report['fine_checks']) == 2
    assert final_report['recommendation_revision'] == 2
    pfc.audit_fine_check_evidence(od_dir, final_report, strict=True)

    # load_design: pass a dirty current_config with enabled continuous zones, stale fixed_port_x_cells, and wrong geometry!
    dirty_cfg = replace(
        _air_3d_config(Nx=15, Ny=10, Nz=6),
        geometry=replace(cfg.geometry, L_dom_m=0.2, H_dom_m=0.1, Lz_m=0.1, L_cell_mm=5.0, t_wall_mm=0.4),
        fluid_A=replace(cfg.fluid_A, u_mps=15.0, mass_flow_kg_s=0.5),
        fluid_B=replace(cfg.fluid_B, u_mps=15.0, mass_flow_kg_s=0.5),
        zones=ZoneInputConfig(enabled=True, axis='continuous', config={'n_ctrl_x': 2, 'n_ctrl_y': 2, 'n_ctrl_z': 1}),
        flags=replace(cfg.flags, port_wall_refine=False, fixed_port_x_cells=(2, 3, 5, 3, 2)),
    ).to_dict()

    # Must reject missing condition_id or grid.
    with pytest.raises(ValueError, match='condition_id'):
        job_mod.load_design(od_dir, ondemand_idx, dirty_cfg, grid='fine')
    with pytest.raises(ValueError, match='grid'):
        job_mod.load_design(od_dir, ondemand_idx, dirty_cfg, condition_id='C1')

    # Load coarse and fine grids explicitly: all fields filled, old fields cleared, mass flows within rtol=1e-12!
    loaded_coarse = job_mod.load_design(od_dir, ondemand_idx, dirty_cfg, condition_id='C1', grid='coarse')
    loaded_fine = job_mod.load_design(od_dir, ondemand_idx, dirty_cfg, condition_id='C1', grid='fine')
    for loaded, exp_grid in ((loaded_coarse, (8, 6, 4)), (loaded_fine, (16, 12, 8))):
        cdict = loaded['config']
        assert (cdict['solver']['Nx'], cdict['solver']['Ny'], cdict['solver']['Nz']) == exp_grid
        assert cdict['zones'] == asdict(ZoneInputConfig())
        assert 'fixed_port_x_cells' not in cdict['flags']
        assert cdict['fluid_A']['mass_flow_kg_s'] is None
        assert cdict['fluid_B']['mass_flow_kg_s'] is None
        row_params = final_report['history'][ondemand_idx]['rounded_params']
        assert cdict['geometry']['L_dom_m'] == pytest.approx(row_params['L_dom_m'], rel=1e-12, abs=0.0)
        assert cdict['geometry']['H_dom_m'] == pytest.approx(row_params['H_dom_m'], rel=1e-12, abs=0.0)
        assert cdict['geometry']['Lz_m'] == pytest.approx(row_params['Lz_m'], rel=1e-12, abs=0.0)
        assert loaded['design_variant'] == 'rounded'
        assert loaded['rounding_applied'] is True
        assert loaded['point_verification_status'] == final_report['history'][ondemand_idx]['point_verification_status']
        assert loaded['recommendation_track'] == final_report['recommendation_track']
        assert loaded['verification_coverage'] == final_report['verification_coverage']

    # pareto_io: export CSV and XLSX and reopen with identical labels!
    csv_path = tmp_path / 'param_pareto.csv'
    xlsx_path = tmp_path / 'param_pareto.xlsx'
    csv_res = export_pareto_data(final_report, csv_path, study_dir=od_dir)
    xlsx_res = export_pareto_data(final_report, xlsx_path, study_dir=od_dir)
    assert csv_res['n_usable'] == 3 and xlsx_res['n_usable'] == 3
    assert csv_res['recommendation_track'] == final_report['recommendation_track']
    assert csv_res['verification_coverage'] == final_report['verification_coverage']

    with csv_path.open(encoding='utf-8-sig', newline='') as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 3
    for row in csv_rows:
        idx = int(row['design_id'])
        assert row['point_verification_status'] == final_report['history'][idx]['point_verification_status']
        assert row['recommendation_track'] == final_report['recommendation_track']
        assert row['verification_coverage'] == final_report['verification_coverage']
        assert (row['is_recommended'] == 'True') == (idx in final_report['recommended_indices'])

    wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        assert wb.sheetnames == ['all_designs', 'pareto_front', 'recommended', 'metadata']
        meta = dict(list(wb['metadata'].values)[1:])
        assert meta['format'] == 'optimization_parametric_v1'
        assert meta['recommendation_track'] == final_report['recommendation_track']
        assert meta['verification_coverage'] == final_report['verification_coverage']
        assert json.loads(meta['recommended_indices']) == final_report['recommended_indices']
        assert json.loads(meta['verified_pareto_indices']) == final_report['verified_pareto_indices']
        assert json.loads(meta['coarse_pareto_indices']) == final_report['coarse_pareto_indices']
        assert json.loads(meta['formal_coarse_pareto_indices']) == final_report['formal_coarse_pareto_indices']
    finally:
        wb.close()

    # records.py: reopen optimization-input.json and optimization.json and verify labels and coarse/fine claims!
    inp_view = read_record(od_dir / 'optimization-input.json')
    assert inp_view['kind'] == 'optimization_input' and inp_view['format'] == 'optimization_parametric_v1'
    rep_view = read_record(od_dir / 'optimization.json')
    assert rep_view['kind'] == 'optimization' and rep_view['format'] == 'optimization_parametric_v1'
    assert rep_view['body']['recommendation_track'] == final_report['recommendation_track']
    assert rep_view['body']['verification_coverage'] == final_report['verification_coverage']
    assert rep_view['body']['recommended_indices'] == final_report['recommended_indices']
    for row in rep_view['body']['history']:
        assert row['batch']['conditions'][0]['claims']['design'] is not None
        if str(row['index']) in final_report['fine_checks']:
            assert row['fine_batch']['conditions'][0]['claims']['design'] is not None
        else:
            assert 'fine_batch' not in row

    # records.py: live report snapshot also parses cleanly for optimization_parametric_v1.
    live_dir = od_dir / 'live'
    live_dir.mkdir(exist_ok=True)
    live_path = live_dir / 'report-1.json'
    live_path.write_text(json.dumps(final_report, indent=2), encoding='utf-8')
    live_view = read_record(live_path)
    assert live_view['kind'] == 'optimization_live'
    assert live_view['format'] == 'optimization_parametric_v1'
    assert live_view['body']['history'][0]['batch'] == {'status': 'not_read_live'}


def test_t_out_kelvin_denominator_and_two_side_heat_bo_mode():
    """T_out uses Kelvin as denominator; BO mode checks both Q_A and -Q_B against 1%."""
    from tm1.postprocess.verification_policy import bo_expected_metric_specs, compare_coarse_fine_metrics

    specs = bo_expected_metric_specs()

    def _row(*, qa: float, qb_uptake: float, ta: float, tb: float, grid: dict[str, int]):
        return {
            'condition_id': 'C1',
            'status': 'completed',
            'grid': grid,
            'metric_specs': specs,
            'metrics': {
                'Q_hot_W': qa,
                'Q_cold_uptake_W': qb_uptake,
                'dP_hot_Pa': 5000.0,
                'dP_cold_Pa': 6000.0,
                'T_out_hot_K': ta,
                'T_out_cold_K': tb,
            },
        }

    # Coarse T_out_hot_K = 370 K (96.85 C); fine 373.5 K (100.35 C):
    # |373.5 - 370| / 373.5 = 0.00937 <= 0.01 (passes in K, would fail 3.5% in C).
    g_c = {'Nx': 8, 'Ny': 6, 'Nz': 4}
    g_f = {'Nx': 16, 'Ny': 12, 'Nz': 8}
    c_rows = [_row(qa=50000.0, qb_uptake=50000.0, ta=370.0, tb=350.0, grid=g_c)]
    f_pass = [_row(qa=50200.0, qb_uptake=50400.0, ta=373.5, tb=353.0, grid=g_f)]
    f_fail_t = [_row(qa=50000.0, qb_uptake=50000.0, ta=375.0, tb=350.0, grid=g_f)]
    f_fail_qb = [_row(qa=50200.0, qb_uptake=50600.0, ta=370.0, tb=350.0, grid=g_f)]

    res_pass = compare_coarse_fine_metrics(c_rows, f_pass, rel_tol=0.01, mode='bo', id_key='condition_id')
    assert res_pass['within_tolerance'] is True
    assert res_pass['per_case'][0]['rel_diffs']['T_out_hot_K'] == pytest.approx(3.5 / 373.5, rel=1e-9)
    assert res_pass['per_case'][0]['heat_max_rel_diff'] == pytest.approx(400.0 / 50400.0, rel=1e-9)

    res_fail_t = compare_coarse_fine_metrics(c_rows, f_fail_t, rel_tol=0.01, mode='bo', id_key='condition_id')
    assert res_fail_t['within_tolerance'] is False
    assert res_fail_t['limiting_metric'] == 'T_out_hot_K'

    res_fail_qb = compare_coarse_fine_metrics(c_rows, f_fail_qb, rel_tol=0.01, mode='bo', id_key='condition_id')
    assert res_fail_qb['within_tolerance'] is False
    assert res_fail_qb['per_case'][0]['rel_diffs']['Q_hot_W'] <= 0.01
    assert res_fail_qb['per_case'][0]['rel_diffs']['Q_cold_uptake_W'] > 0.01
    assert res_fail_qb['per_case'][0]['heat_max_rel_diff'] == pytest.approx(600.0 / 50600.0, rel=1e-9)


def test_pareto_io_skips_failed_rows_and_rejects_tampered_indices(tmp_path, monkeypatch):
    """Export skips failed rows (no fabricated coordinates) and rejects out-of-range/tampered indices."""
    study_dir = tmp_path / 'skip_failed_study'
    _build_synthetic_study(
        study_dir,
        n_designs=2,
        coarse_specs={
            0: {'Q_cold': 62000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
            1: {'Q_cold': 60000.0, 'dP_A': 12000.0, 'formal': False, 'fail_stage': 'solve', 'fail_kind': 'not_converged'},
        },
        monkeypatch=monkeypatch,
    )
    report = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
    csv_path = tmp_path / 'skip_failed.csv'
    res = export_pareto_data(report, csv_path, study_dir=study_dir)
    assert res['n_usable'] == 1
    with csv_path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert [int(r['design_id']) for r in rows] == [0]

    # Tampered recommended_indices pointing to a failed row must raise ValueError / FineCheckEvidenceError.
    tampered = deepcopy(report)
    tampered['recommended_indices'] = [1]
    with pytest.raises((ValueError, pfc.FineCheckEvidenceError), match='failed|non-usable|tamper|index|recommended|disagrees'):
        export_pareto_data(tampered, tmp_path / 'tampered.csv', study_dir=study_dir)


def test_fine_check_worker_cancellation(tmp_path, monkeypatch):
    """On-demand optimization.fine_check honors RunControl.cancel_check cleanly without corrupting report."""
    study_dir = tmp_path / 'cancel_study'
    _build_synthetic_study(study_dir, n_designs=2, fine_check_cfg={'enabled': False}, monkeypatch=monkeypatch)

    cancel_ev = Event()
    cancel_ev.set()

    class _CancelCtx:
        cli = False
        job_directory = None
        control = RunControl(cpu_threads=1, cancel_check=cancel_ev.is_set)
        output_directory = None
        cause = None

        @staticmethod
        def pause_check():
            return False

        @staticmethod
        def emit(kind, data):
            pass

    out_dir = tmp_path / 'cancel_out'
    res = job_mod.fine_check(
        {'study_dir': str(study_dir), 'mode': 'single', 'design_index': 0, 'output_dir': str(out_dir), 'workers': 1},
        _CancelCtx(),
    )
    assert res['state'] == 'cancelled'
    assert not (out_dir / 'optimization.json').exists()


def test_low_re_policy_pr4b3_cap_1_vs_pr4b_frozen_005_and_export_shares(tmp_path, monkeypatch):
    """PR 4b3 cap=1.0 admits >5% low-Re strictly as exploration and records coarse/fine shares; PR 4b cap=0.05 stays locked."""
    # 1. PR 4b3 study with cap=1.0 and water-like low-Re share 0.42 (coarse) -> 0.45 (fine).
    pr4b3_dir = tmp_path / 'pr4b3_low_re'
    coarse_specs = {
        0: {
            'Q_cold': 62000.0,
            'dP_A': 12000.0,
            'formal': False,
            'exploration': True,
            'transfer_flags': [],
            'low_re_share': {'A': 0.0, 'B': 0.42},
        },
        1: {
            'Q_cold': 65000.0,
            'dP_A': 14000.0,
            'formal': False,
            'exploration': True,
            'transfer_flags': [],
            'low_re_share': {'A': 0.0, 'B': 0.31},
        },
    }
    _build_synthetic_study(
        pr4b3_dir,
        n_designs=2,
        coarse_specs=coarse_specs,
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
        allow_calibration_transfer=False,
        monkeypatch=monkeypatch,
    )

    seen_caps = []

    def ok_pr4b3_fine(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_coarse_rnd = out_p.name.startswith('.staging_coarse_')
        seen_caps.append((kwargs['max_low_re_heat_share'], kwargs['low_re_eligibility_cap'], kwargs['include_low_re_margin']))
        return _write_fake_batch(
            out_p,
            conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0 if is_coarse_rnd else 62100.0, 'Q_cold': 62000.0 if is_coarse_rnd else 62100.0, 'dP_A': 12000.0 if is_coarse_rnd else 12020.0, 'dP_B': 8000.0 if is_coarse_rnd else 8010.0},
            formal=False,
            exploration=True,
            transfer_flags=[],
            low_re_share={'A': 0.0, 'B': 0.42 if is_coarse_rnd else 0.45},
            policy={
                'allow_nu_re_extrapolation': False,
                'allow_low_re_corners': kwargs['allow_low_re_corners'],
                'max_low_re_heat_share': kwargs['max_low_re_heat_share'],
                'allow_df_speed_admission': kwargs['allow_df_speed_admission'],
                'allow_calibration_transfer': kwargs['allow_calibration_transfer'],
            },
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_pr4b3_fine)
    rep = pfc.verify_parametric_design(pr4b3_dir, 0, workers=1)
    assert seen_caps == [(1.0, 1.0, True), (1.0, 1.0, True)]
    assert rep['recommendation_track'] == 'exploration'
    assert rep['recommended_indices'] == [0]
    assert rep['history'][0]['point_verification_status'] == 'passed_exploration'
    fc0 = rep['fine_checks']['0']
    assert fc0['low_re_heat_share']['raw_coarse_max'] == {'A': 0.0, 'B': 0.42}
    assert fc0['low_re_heat_share']['coarse_max'] == {'A': 0.0, 'B': 0.42}
    assert fc0['low_re_heat_share']['fine_max'] == {'A': 0.0, 'B': 0.45}
    pfc.audit_fine_check_evidence(pr4b3_dir, rep, strict=True)

    # Export preserves coarse and fine per-side low-Re shares.
    csv_path = tmp_path / 'pr4b3_low_re.csv'
    export_pareto_data(rep, csv_path, study_dir=pr4b3_dir)
    with csv_path.open(encoding='utf-8-sig', newline='') as f:
        rows = {int(r['design_id']): r for r in csv.DictReader(f)}
    assert float(rows[0]['coarse_low_re_heat_share_A']) == pytest.approx(0.0)
    assert float(rows[0]['coarse_low_re_heat_share_B']) == pytest.approx(0.42)
    assert float(rows[0]['fine_low_re_heat_share_A']) == pytest.approx(0.0)
    assert float(rows[0]['fine_low_re_heat_share_B']) == pytest.approx(0.45)

    # 2. PR 4b archive frozen at max_low_re_heat_share=0.05 keeps 0.05 cap and rejects 0.08 share.
    pr4b_dir = tmp_path / 'pr4b_frozen_005'
    _build_synthetic_study(
        pr4b_dir,
        n_designs=2,
        coarse_specs={
            0: {'Q_cold': 62000.0, 'dP_A': 12000.0, 'formal': False, 'exploration': True, 'transfer_flags': [], 'low_re_share': {'A': 0.0, 'B': 0.03}},
        },
        allow_low_re_corners=True,
        max_low_re_heat_share=0.05,
        allow_calibration_transfer=False,
        monkeypatch=monkeypatch,
    )

    def bad_008_fine(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_coarse_rnd = out_p.name.startswith('.staging_coarse_')
        assert kwargs['max_low_re_heat_share'] == 0.05
        assert kwargs['low_re_eligibility_cap'] == 0.05
        return _write_fake_batch(
            out_p,
            conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=False,
            exploration=is_coarse_rnd,
            fail_stage=None if is_coarse_rnd else 'qualification',
            fail_kind=None if is_coarse_rnd else 'applicability',
            transfer_flags=[],
            low_re_share={'A': 0.0, 'B': 0.03 if is_coarse_rnd else 0.08},
            policy={
                'allow_nu_re_extrapolation': False,
                'allow_low_re_corners': True,
                'max_low_re_heat_share': 0.05,
                'allow_df_speed_admission': False,
                'allow_calibration_transfer': False,
            },
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', bad_008_fine)
    rep_005 = pfc.verify_parametric_design(pr4b_dir, 0, workers=1)
    assert rep_005['history'][0]['point_verification_status'] == 'flipped'
    assert rep_005['recommended_indices'] == []
    assert rep_005['fine_checks']['0']['low_re_heat_share']['fine_max'] == {'A': 0.0, 'B': 0.08}
    pfc.audit_fine_check_evidence(pr4b_dir, rep_005, strict=True)


def test_manufacturable_rounding_steps_idempotence_and_bound_clamping():
    """Verify exact manufacturable rounding steps, inward bound clamping, no-grid-point reject, and idempotence."""
    from tm1.applications.optimization.parametric_space import build_parametric_space

    # Fixed Shanghai-like envelope (L_dom = 0.182 m = 182 mm) with all 5 manufacturable variables active.
    base_cfg = replace(
        _air_3d_config(Nx=52, Ny=24, Nz=9, df_mode='cfd_smooth'),
        geometry=replace(
            _air_3d_config(Nx=52, Ny=24, Nz=9, df_mode='cfd_smooth').geometry,
            L_dom_m=0.182,
            H_dom_m=0.042,
            Lz_m=0.042,
            L_cell_mm=7.0,
            t_wall_mm=0.6,
        ),
        flags=replace(_air_3d_config(Nx=52, Ny=24, Nz=9).flags, fixed_port_x_cells=(2, 12, 24, 12, 2)),
    )
    conds = [('C1', base_cfg, 0.011, 0.008)]
    port_tpl = {
        'kind': 'partial_template',
        'side_B': {
            'dir': 3,
            'in_ctr_frac': 154.0 / 182.0,
            'in_w_frac': 42.0 / 182.0,
            'out_ctr_frac': 28.0 / 182.0,
            'out_w_frac': 42.0 / 182.0,
        },
    }
    space = build_parametric_space(
        conds,
        variables=('L_cell_mm', 't_wall_mm', 'w_frac', 'in_ctr_frac', 'out_ctr_frac'),
        bounds=((6.0, 8.0), (0.3, 0.6), (0.18, 0.28), (0.65, 0.85), (0.15, 0.28)),
        port_template=port_tpl,
        arrangement='cross',
        objective_mode='pareto_q_dp',
    )

    # 1. Exact half-up steps + bound-crossing inward clamps on w_frac (50.94mm->51mm>0.28 -> clamp 50mm),
    #    in_ctr_frac (154.61mm->155mm>0.85 -> clamp 154mm), out_ctr_frac (27.39mm->27mm<0.15 -> clamp 28mm).
    raw_x = [6.05, 0.325, 0.2799, 0.8495, 0.1505]
    r1 = pfc.round_parametric_design(space, raw_x)
    assert r1['applied'] is True
    assert r1['same_as_raw'] is False
    assert r1['analytic_feasible'] is True
    assert r1['rounded_x_decision'][0] == 6.1
    assert r1['rounded_x_decision'][1] == 0.35
    assert r1['rounded_port_lengths_mm']['w_mm'] == 50.0
    assert r1['rounded_port_lengths_mm']['in_ctr_mm'] == 154.0
    assert r1['rounded_port_lengths_mm']['out_ctr_mm'] == 28.0
    assert r1['rounded_x_decision'][2] == pytest.approx(50.0 / 182.0, rel=0.0, abs=1e-15)
    assert r1['rounded_x_decision'][3] == pytest.approx(154.0 / 182.0, rel=0.0, abs=1e-15)
    assert r1['rounded_x_decision'][4] == pytest.approx(28.0 / 182.0, rel=0.0, abs=1e-15)
    assert r1['bound_clamped_variables'] == ['w_frac', 'in_ctr_frac', 'out_ctr_frac']
    # Every rounded value strictly inside study box bounds.
    for val, (lo, hi) in zip(r1['rounded_x_decision'], space.bounds):
        assert lo <= val <= hi

    # 2. Idempotence: rounding an already-rounded point returns same_as_raw=True and identical vector.
    r2 = pfc.round_parametric_design(space, r1['rounded_x_decision'])
    assert r2['same_as_raw'] is True
    assert r2['rounded_x_decision'] == r1['rounded_x_decision']
    assert r2['bound_clamped_variables'] == []
    assert r2['analytic_feasible'] is True

    # 3. Continuous variable bound crossing: [6.03, 8.0] with raw 6.04 -> nearest 6.0 crosses lower bound -> clamp to 6.1.
    space_tight_l = build_parametric_space(
        conds,
        variables=('L_cell_mm', 't_wall_mm'),
        bounds=((6.03, 8.0), (0.3, 0.6)),
        port_template=port_tpl,
        arrangement='cross',
        objective_mode='pareto_q_dp',
    )
    r_tight = pfc.round_parametric_design(space_tight_l, [6.04, 0.44])
    assert r_tight['analytic_feasible'] is True
    assert r_tight['rounded_x_decision'] == [6.1, 0.45]
    assert r_tight['bound_clamped_variables'] == ['L_cell_mm']

    # 4. Negative: box interval contains NO manufacturable grid step -> analytic_feasible=False.
    space_empty_step = build_parametric_space(
        conds,
        variables=('L_cell_mm', 't_wall_mm'),
        bounds=((6.02, 6.08), (0.3, 0.6)),
        port_template=port_tpl,
        arrangement='cross',
        objective_mode='pareto_q_dp',
    )
    r_none = pfc.round_parametric_design(space_empty_step, [6.05, 0.45])
    assert r_none['analytic_feasible'] is False
    assert r_none['rounded_x_decision'] is None
    assert any('rounding_no_grid_point_in_bounds:L_cell_mm' in msg for msg in r_none['analytic_reasons'])


def test_manufacturable_rounding_analytic_reject_and_rounded_coarse_vs_fine_pipeline(tmp_path, monkeypatch):
    """Test analytic reject on rounding (0 solves) and full rounded-coarse vs rounded-fine 1% pipeline + tamper checks."""
    # 1. Analytic reject negative: construct a legal-seed study whose Sobol initial design lies in
    #    [6.96, 7.04] x [0.476, 0.52] (picking a design with t_wall_mm in [0.475, 0.49)) so rounding
    #    to (7.0, 0.50) pushes core mass above M_max_kg.
    from tm1.applications.optimization.parametric_objectives import core_solid_mass_kg

    m_raw_max = core_solid_mass_kg('Gyroid', 6.96, 0.484, 1.0, 0.5, 0.5)['core_mass_kg']
    m_rnd = core_solid_mass_kg('Gyroid', 7.0, 0.50, 1.0, 0.5, 0.5)['core_mass_kg']
    assert m_raw_max < m_rnd
    m_cap = 0.5 * (m_raw_max + m_rnd)

    # Under PR 4d D1-A (screen_rounded=True), Layer 1 rejects this box before any 3D solve.
    with pytest.raises(ValueError, match='analytic pre-screen found only 0 feasible initial designs'):
        _build_synthetic_study(
            tmp_path / 'rounding_blocked_by_l1b',
            n_designs=2,
            variables=('L_cell_mm', 't_wall_mm'),
            bounds=((6.96, 7.04), (0.476, 0.52)),
            M_max_kg=m_cap,
            monkeypatch=monkeypatch,
        )

    # Bypass Layer 1 rounded screen ONLY to construct an on-disk study exercising PR 4c's
    # defense-in-depth rounding_analytic_reject path inside verify_parametric_design.
    from tm1.applications.optimization.parametric_space import ParametricSpace

    rej_dir = tmp_path / 'rounding_analytic_reject'
    with monkeypatch.context() as mp_l1b:
        orig_build_space = opt.build_parametric_space

        def _build_unrounded(*args, **kwargs):
            sp = orig_build_space(*args, **kwargs)
            object.__setattr__(sp, 'screen_rounded', False)
            return sp

        mp_l1b.setattr(opt, 'build_parametric_space', _build_unrounded)
        mp_l1b.setattr(
            ParametricSpace,
            'layer1_prescreen_policy',
            lambda self: {
                'version': 'layer1_v1',
                'screen_rounded': True,
                'screen_air_1d_df': True,
                'air_1d_df_scope': 'all_air_sides',
                'screen_inlet_re': True,
                'effective_preparation_extrap_allow': self.effective_preparation_extrap_allow,
            },
        )
        _build_synthetic_study(
            rej_dir,
            n_designs=2,
            variables=('L_cell_mm', 't_wall_mm'),
            bounds=((6.96, 7.04), (0.476, 0.52)),
            M_max_kg=m_cap,
            monkeypatch=monkeypatch,
        )
    opt_rej = json.loads((rej_dir / 'optimization.json').read_text(encoding='utf-8'))
    rej_idx = next(
        r['index'] for r in opt_rej['history']
        if r['status'] == 'completed' and r['x_decision'][1] >= 0.475 and r['x_decision'][1] < 0.49
    )

    solver_calls = []
    monkeypatch.setattr(
        pfc,
        'evaluate_compact_condition_batch',
        lambda *a, **kw: solver_calls.append(a) or (_ for _ in ()).throw(AssertionError('should not solve')),
    )
    rep_rej = pfc.verify_parametric_design(rej_dir, rej_idx, workers=1)
    assert solver_calls == []
    assert rep_rej['history'][rej_idx]['point_verification_status'] == 'flipped'
    fc_rej = rep_rej['fine_checks'][str(rej_idx)]
    assert fc_rej['rounding']['analytic_feasible'] is False
    assert any('rounding_analytic_reject:exceeds_M_max_kg' in r for r in fc_rej['flip_reasons'])
    assert rep_rej['recommended_indices'] == []
    pfc.audit_fine_check_evidence(rej_dir, rep_rej, strict=True)
    # records.py marks fine_batch as not_run when rounding rejected analytically.
    rec_view_rej = read_record(rej_dir / 'optimization.json')
    assert rec_view_rej['body']['history'][rej_idx]['fine_batch'] == {'status': 'not_run'}

    # 2. Full rounded-coarse vs rounded-fine pipeline when same_as_raw=False.
    rnd_dir = tmp_path / 'rounding_full_pipeline'
    _build_synthetic_study(
        rnd_dir,
        n_designs=2,
        variables=('L_cell_mm', 't_wall_mm'),
        bounds=((6.0, 8.0), (0.3, 0.6)),
        coarse_specs={0: {'Q_cold': 60000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False}},
        monkeypatch=monkeypatch,
    )
    opt_rnd = json.loads((rnd_dir / 'optimization.json').read_text(encoding='utf-8'))
    raw_x0 = opt_rnd['history'][0]['x_decision']
    assert raw_x0[0] != round(raw_x0[0], 1) or raw_x0[1] != round(raw_x0[1] * 20) / 20.0

    stage_calls = []

    def rounded_coarse_and_fine(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_coarse_rnd = out_p.name.startswith('.staging_coarse_')
        stage_calls.append(('coarse_rounded' if is_coarse_rnd else 'fine', conditions[0][1].geometry.L_cell_mm, conditions[0][1].geometry.t_wall_mm))
        if is_coarse_rnd:
            # Rounded coarse differs by +4% from raw coarse (60000 -> 62400 W), which would fail 1% if compared against raw!
            return _write_fake_batch(
                out_p, conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62400.0, 'Q_cold': 62400.0, 'dP_A': 12600.0, 'dP_B': 8000.0},
                formal=True,
                policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
            )
        # Rounded fine agrees within 0.25% of rounded coarse (62400 -> 62550 W, 12600 -> 12630 Pa) -> MUST PASS!
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62550.0, 'Q_cold': 62550.0, 'dP_A': 12630.0, 'dP_B': 8010.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', rounded_coarse_and_fine)
    rep_ok = pfc.verify_parametric_design(rnd_dir, 0, workers=1)
    assert len(stage_calls) == 2
    assert stage_calls[0][0] == 'coarse_rounded' and stage_calls[1][0] == 'fine'
    assert stage_calls[0][1:] == stage_calls[1][1:]  # Exact same rounded (L_cell, t_wall) on coarse and fine!
    assert rep_ok['history'][0]['point_verification_status'] == 'passed_formal'
    assert rep_ok['recommended_indices'] == [0]
    fc_ok = rep_ok['fine_checks']['0']
    assert fc_ok['rounding']['same_as_raw'] is False
    assert fc_ok['rounding']['coarse_rounded_directory'] == f"{fc_ok['directory']}/coarse_rounded"
    assert fc_ok['rounding']['delta_U_coarse'] == pytest.approx((62400.0 - 60000.0) / 50000.0, rel=1e-12)
    assert fc_ok['rounding']['delta_R_coarse'] == pytest.approx((12600.0 - 12000.0) / 30000.0, rel=1e-12)
    assert fc_ok['rounding']['delta_U_fine'] == pytest.approx((62550.0 - 60000.0) / 50000.0, rel=1e-12)
    assert fc_ok['rounding']['delta_R_fine'] == pytest.approx((12630.0 - 12000.0) / 30000.0, rel=1e-12)
    pfc.audit_fine_check_evidence(rnd_dir, rep_ok, strict=True)

    # records.py exposes coarse_rounded_batch alongside raw batch and fine_batch.
    rec_view_ok = read_record(rnd_dir / 'optimization.json')
    assert 'coarse_rounded_batch' in rec_view_ok['body']['history'][0]
    assert rec_view_ok['body']['history'][0]['coarse_rounded_batch']['status'] == 'completed'

    # pareto_io exports raw, rounded_coarse, fine, and deltas cleanly.
    csv_rnd = tmp_path / 'rounded_export.csv'
    export_pareto_data(rep_ok, csv_rnd, study_dir=rnd_dir)
    with csv_rnd.open(encoding='utf-8-sig', newline='') as f:
        erows = {int(r['design_id']): r for r in csv.DictReader(f)}
    assert erows[0]['rounding_applied'] == 'True'
    assert erows[0]['rounding_same_as_raw'] == 'False'
    assert float(erows[0]['rounded_coarse_U']) == pytest.approx(62400.0 / 50000.0)
    assert float(erows[0]['fine_U']) == pytest.approx(62550.0 / 50000.0)
    assert float(erows[0]['delta_U_fine']) == pytest.approx((62550.0 - 60000.0) / 50000.0)

    # Tampering with coarse_rounded metrics fails audit_fine_check_evidence!
    rc_m = rnd_dir / fc_ok['rounding']['coarse_rounded_directory'] / 'condition_001/run/metrics.json'
    rc_bytes = rc_m.read_bytes()
    rc_m.unlink()
    with pytest.raises(pfc.FineCheckEvidenceError, match='missing metrics file'):
        pfc.audit_fine_check_evidence(rnd_dir, rep_ok, strict=True)
    rc_m.write_bytes(rc_bytes)


# ---------------------------------------------------------------------------
# 4. Astra r1 regression tests (H1-H7, M1, M2, M4)
# ---------------------------------------------------------------------------


def test_h1_real_worker_zero_solve_single_and_auto_pass_public_schema(tmp_path, monkeypatch):
    """H1: Real worker zero-solve single and auto terminal notifications, status, events, and JobStore pass Catalog."""
    from tm1.applications.protocol.catalog import Catalog
    from tm1.applications.worker.job_store import JobStore
    from tests.python.worker.client import worker

    from tm1.applications.optimization.parametric_space import ParametricSpace

    study_single = tmp_path / 'h1_study_single'
    study_auto = tmp_path / 'h1_study_auto'
    with monkeypatch.context() as mp_l1b:
        orig_build_space = opt.build_parametric_space

        def _build_unrounded(*args, **kwargs):
            sp = orig_build_space(*args, **kwargs)
            object.__setattr__(sp, 'screen_rounded', False)
            return sp

        mp_l1b.setattr(opt, 'build_parametric_space', _build_unrounded)
        mp_l1b.setattr(
            ParametricSpace,
            'layer1_prescreen_policy',
            lambda self: {
                'version': 'layer1_v1',
                'screen_rounded': True,
                'screen_air_1d_df': True,
                'air_1d_df_scope': 'all_air_sides',
                'screen_inlet_re': True,
                'effective_preparation_extrap_allow': self.effective_preparation_extrap_allow,
            },
        )
        for sdir in (study_single, study_auto):
            _build_synthetic_study(
                sdir,
                n_designs=2,
                variables=('L_cell_mm', 't_wall_mm'),
                bounds=((7.01, 7.04), (0.40, 0.50)),
                monkeypatch=monkeypatch,
            )

    catalog = Catalog()
    missing_lib = str(tmp_path / 'nonexistent_solver.pyd')

    # Single mode via real worker subprocess.
    jobs_single = tmp_path / 'jobs_single'
    with worker(jobs_single, native_library=missing_lib) as client:
        snap = client.call(
            'job.submit',
            {
                'idempotency_key': 'h1-single-01',
                'route': 'optimization.fine_check',
                'cpu_limit': 1,
                'args': {'study_dir': str(study_single), 'mode': 'single', 'design_index': 0, 'workers': 1},
            },
        )
        job_id = snap['job_id']
        status = client.wait_state(job_id, ('completed', 'failed', 'cancelled'))
        assert status['state'] == 'completed'
        assert status['summary'] == {}
        assert Path(status['outputs']['report']).is_file()
        assert Path(status['outputs']['fine_check']).is_file()
        events = client.call('job.events', {'job_id': job_id, 'after_seq': 0, 'until_seq': status['last_seq'], 'limit': 100})
        catalog.validate('job.status', 'result', status)
        catalog.validate('job.events', 'result', events)
        assert any(ev.get('data', {}).get('state') == 'completed' for ev in events['events'])
        assert any(ev.get('data', {}).get('state') == 'completed' for ev in client.events)
    reopened_single = JobStore(jobs_single).get(job_id).snapshot()
    catalog.validate('job.status', 'result', reopened_single)
    assert reopened_single['summary'] == {}
    assert json.loads((study_single / 'optimization.json').read_text(encoding='utf-8'))['recommendation_revision'] == 1

    # Auto mode via real worker subprocess.
    jobs_auto = tmp_path / 'jobs_auto'
    with worker(jobs_auto, native_library=missing_lib) as client:
        snap = client.call(
            'job.submit',
            {
                'idempotency_key': 'h1-auto-01',
                'route': 'optimization.fine_check',
                'cpu_limit': 1,
                'args': {'study_dir': str(study_auto), 'mode': 'auto', 'k_fine': 2, 'max_extra_after_flips': 0, 'workers': 1},
            },
        )
        job_id = snap['job_id']
        status = client.wait_state(job_id, ('completed', 'failed', 'cancelled'))
        assert status['state'] == 'completed'
        assert status['summary'] == {}
        assert Path(status['outputs']['report']).is_file()
        events = client.call('job.events', {'job_id': job_id, 'after_seq': 0, 'until_seq': status['last_seq'], 'limit': 100})
        catalog.validate('job.status', 'result', status)
        catalog.validate('job.events', 'result', events)
        assert any(ev.get('data', {}).get('state') == 'completed' for ev in events['events'])
        assert any(ev.get('data', {}).get('state') == 'completed' for ev in client.events)
    reopened_auto = JobStore(jobs_auto).get(job_id).snapshot()
    catalog.validate('job.status', 'result', reopened_auto)
    assert reopened_auto['summary'] == {}
    assert json.loads((study_auto / 'optimization.json').read_text(encoding='utf-8'))['recommendation_revision'] == 2


def test_h2_incomplete_eligibility_corrupt_conservation_and_disk_metrics_rejected(tmp_path, monkeypatch):
    """H2: Missing qualification/claims/acceptance, bad conservation, or corrupt disk metrics abort cleanly."""
    study_dir = tmp_path / 'h2_study'
    _build_synthetic_study(study_dir, n_designs=2, monkeypatch=monkeypatch)

    # 1. Missing claims on a completed condition row cannot bypass physical rejection via cached eligibility.
    b_path = study_dir / 'design_0000/batch.json'
    orig_batch = b_path.read_text(encoding='utf-8')
    b_doc = json.loads(orig_batch)
    b_doc['conditions'][0].pop('claims')
    b_doc['conditions'][0]['qualification']['physical']['passed'] = False
    b_doc['conditions'][0]['acceptance']['passed'] = False
    b_path.write_text(json.dumps(b_doc, indent=2) + '\n', encoding='utf-8')
    opt_doc = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
    with pytest.raises(pfc.FineCheckEvidenceError, match='missing raw qualification, claims, or acceptance'):
        pfc.audit_fine_check_evidence(study_dir, opt_doc, strict=True)
    b_path.write_text(orig_batch, encoding='utf-8')

    # 2. Tampering energy_imbalance_rel to 0.9 in metrics.json fails conservation check.
    m_path = study_dir / 'design_0000/condition_001/run/metrics.json'
    orig_m = m_path.read_text(encoding='utf-8')
    m_doc = json.loads(orig_m)
    m_doc['metrics']['energy_imbalance_rel']['value'] = 0.9
    m_path.write_text(json.dumps(m_doc, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(pfc.FineCheckEvidenceError, match='energy_imbalance_rel'):
        pfc.audit_fine_check_evidence(study_dir, opt_doc, strict=True)
    m_path.write_text(orig_m, encoding='utf-8')

    # 3. Corrupt metrics.json written on disk during fine solve aborts before publish (no in-memory bypass, rev stays 0).
    def corrupt_fine_disk(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        res = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )
        if not out_p.name.startswith('.staging_coarse_'):
            (out_p / 'condition_001/run/metrics.json').write_text('{}', encoding='utf-8')
        return res

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', corrupt_fine_disk)
    with pytest.raises(pfc.FineCheckEvidenceError, match='corrupt metrics file'):
        pfc.verify_parametric_design(study_dir, 0, workers=1)
    after_corrupt = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
    assert after_corrupt['recommendation_revision'] == 0
    assert after_corrupt['fine_checks'] == {}
    assert after_corrupt['recommended_indices'] == []

    # 4. Genuine pre-qualification physical failure (stage='prepare', no qualification/claims/acceptance) -> fine_failed_physical.
    def prep_fail_fine(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_coarse = out_p.name.startswith('.staging_coarse_')
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        if is_coarse:
            return _write_fake_batch(
                out_p, conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
                formal=True, policy=pol,
            )
        out = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=False, fail_stage='prepare', fail_kind='preparation', policy=pol,
        )
        # Match real PR 4b/4b3 prepare-failure rows that have no qualification/claims/acceptance.
        bd = json.loads((out_p / 'batch.json').read_text(encoding='utf-8'))
        bd['conditions'][0]['qualification'] = None
        bd['conditions'][0]['claims'] = None
        bd['conditions'][0]['acceptance'] = None
        (out_p / 'batch.json').write_text(json.dumps(bd, indent=2) + '\n', encoding='utf-8')
        return out

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', prep_fail_fine)
    rep_fail = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep_fail['fine_checks']['0']['point_verification_status'] == 'fine_failed_physical'
    assert rep_fail['fine_checks']['0']['failure_kind'] == 'preparation'
    pfc.audit_fine_check_evidence(study_dir, rep_fail, strict=True)


def test_h3_tampered_summary_unchecked_formal_pool_and_missing_sha_rejected(tmp_path, monkeypatch):
    """H3: Hiding an unchecked formal point, tampering fine_checks summary copies, or removing SHA all fail audit."""
    coarse_specs = {
        0: {'Q_cold': 60000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
        1: {'Q_cold': 63000.0, 'dP_A': 13000.0, 'formal': False, 'exploration': True, 'transfer_flags': ['A:size_transfer']},
    }
    study_dir = tmp_path / 'h3_study'
    _build_synthetic_study(
        study_dir, n_designs=2, coarse_specs=coarse_specs,
        allow_calibration_transfer=True, monkeypatch=monkeypatch,
    )

    # 1. Tamper unchecked formal history[0]['feasible'] = False (keeping objectives.feasible=True and batch intact).
    opt_path = study_dir / 'optimization.json'
    orig_opt = opt_path.read_text(encoding='utf-8')
    tampered = json.loads(orig_opt)
    tampered['history'][0]['feasible'] = False
    opt_path.write_text(json.dumps(tampered, indent=2) + '\n', encoding='utf-8')

    with pytest.raises(pfc.FineCheckEvidenceError, match='feasible'):
        pfc.audit_fine_check_evidence(study_dir, tampered, strict=True)
    with pytest.raises(pfc.FineCheckEvidenceError):
        pfc.verify_parametric_design(study_dir, 1, workers=1)
    with pytest.raises(pfc.FineCheckEvidenceError):
        read_record(opt_path)
    with pytest.raises((ValueError, pfc.FineCheckEvidenceError), match='feasible|disagree'):
        export_pareto_data(tampered, tmp_path / 'h3_bad.csv', study_dir=study_dir)
    # Even if top-level coarse index sets are also rewritten to hide design 0, audit catches it.
    tampered_indices = deepcopy(tampered)
    tampered_indices['coarse_pareto_indices'] = [1]
    tampered_indices['formal_coarse_pareto_indices'] = []
    with pytest.raises((ValueError, pfc.FineCheckEvidenceError), match='feasible|disagree'):
        export_pareto_data(tampered_indices, tmp_path / 'h3_bad_idx.csv', study_dir=study_dir)
    opt_path.write_text(orig_opt, encoding='utf-8')

    # 2. Verify design 0 legitimately, then tamper optimization.json fine_checks['0'] without touching fine_check.json.
    def ok_fine(conditions, *, output_dir, **kwargs):
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_fine)
    rep = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep['recommended_indices'] == [0]

    # Tamper fine_objectives.U, rounded_params.L_dom_m, low_re_heat_share.fine_max.B inside optimization.json copy.
    t_sum = deepcopy(rep)
    t_sum['fine_checks']['0']['fine_objectives']['U'] = 900.0
    t_sum['fine_checks']['0']['rounding']['rounded_params']['L_dom_m'] = 999.0
    t_sum['fine_checks']['0']['low_re_heat_share']['fine_max']['B'] = 0.99
    with pytest.raises(pfc.FineCheckEvidenceError, match='disagrees with audited fine_check.json'):
        pfc.audit_fine_check_evidence(study_dir, t_sum, strict=True)
    with pytest.raises(pfc.FineCheckEvidenceError):
        export_pareto_data(t_sum, tmp_path / 'h3_tampered_sum.csv', study_dir=study_dir)

    # 3. Missing record_sha256 must fail audit.
    t_no_sha = deepcopy(rep)
    t_no_sha['fine_checks']['0'].pop('record_sha256')
    with pytest.raises(pfc.FineCheckEvidenceError, match='record_sha256'):
        pfc.audit_fine_check_evidence(study_dir, t_no_sha, strict=True)


def test_h4_builtin_auto_preserves_concurrent_ondemand_and_auto_checks_expected_revision(tmp_path, monkeypatch):
    """H4: Built-in auto end never clobbers concurrent on-demand commit; mode=auto enforces expected_revision and status."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}
    study_dir = tmp_path / 'h4_builtin_race'
    coarse_metrics = {
        0: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
        1: {'Q_hot': 65000.0, 'Q_cold': 65000.0, 'dP_A': 14000.0, 'dP_B': 8000.0},
    }

    def fake_coarse(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.split('_')[1])
        m = coarse_metrics[idx]
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: m,
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    def fake_fine(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.split('_')[2])
        m = coarse_metrics[idx]
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: m,
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    real_run_auto = pfc.run_automatic_fine_checks

    def interleaved_run_auto(s_dir, **kwargs):
        res = real_run_auto(s_dir, **kwargs)
        # Concurrent on-demand check of design 1 commits rev 2 right before study end finally:!
        pfc.verify_parametric_design(s_dir, 1, expected_revision=1, workers=1)
        return res

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', fake_coarse)
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', fake_fine)
    monkeypatch.setattr(opt, 'run_automatic_fine_checks', interleaved_run_auto)

    returned = opt.run_parametric_optimization(
        conds,
        output_dir=study_dir,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open',
        arrangement='cross',
        method='sobol',
        n_init=2,
        n_iter=0,
        seed=7,
        fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0, 'fine_metric_tol': FINE_METRIC_TOL},
        workers=1,
    )
    on_disk = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
    assert on_disk['recommendation_revision'] == 2
    assert on_disk['recommended_indices'] == [0, 1]
    assert returned['recommendation_revision'] == 2
    assert returned['recommended_indices'] == [0, 1]
    assert on_disk['stage'] == 'finished'
    pfc.audit_fine_check_evidence(study_dir, on_disk, strict=True)

    # 2. mode='auto' rejects stale expected_revision (both direct API and worker route).
    with pytest.raises(pfc.StaleRecommendationError, match='expected revision 0'):
        pfc.run_automatic_fine_checks(study_dir, expected_revision=0, workers=1)

    class _Ctx:
        cli = False
        job_directory = None
        control = RunControl(cpu_threads=1)
        output_directory = None
        cause = None

        @staticmethod
        def pause_check():
            return False

        @staticmethod
        def emit(kind, data):
            pass

    stale_res = job_mod.fine_check(
        {'study_dir': str(study_dir), 'mode': 'auto', 'expected_revision': 0, 'workers': 1},
        _Ctx(),
    )
    assert stale_res['state'] == 'failed'
    assert stale_res['error']['code'] == 'optimization.stale_recommendation'

    # 3. Non-completed study (status='running') rejected by both single and auto.
    running_dir = tmp_path / 'h4_running'
    _build_synthetic_study(running_dir, n_designs=2, monkeypatch=monkeypatch)
    r_path = running_dir / 'optimization.json'
    r_doc = json.loads(r_path.read_text(encoding='utf-8'))
    r_doc['status'] = 'running'
    r_path.write_text(json.dumps(r_doc, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='completed parametric study'):
        pfc.verify_parametric_design(running_dir, 0, workers=1)
    with pytest.raises(ValueError, match='completed parametric study'):
        pfc.run_automatic_fine_checks(running_dir, workers=1)


def test_h5_failed_publish_cleans_up_for_retry_cancel_before_lock_and_output_dir_atomicity(tmp_path, monkeypatch):
    """H5: OSError on optimization.json rolls back cleanly for retry; cancel before lock stops publish; output_dir stays absent on failure."""
    study_dir = tmp_path / 'h5_study'
    _build_synthetic_study(study_dir, n_designs=2, monkeypatch=monkeypatch)

    def ok_fine(conditions, *, output_dir, **kwargs):
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_fine)

    # 1. OSError while writing optimization.json leaves revision 0 and allows immediate retry!
    real_write_text = pfc.write_text
    fail_once = {'armed': True}

    def flaky_write_text(path, text):
        if Path(path).name == 'optimization.json' and fail_once['armed']:
            fail_once['armed'] = False
            raise OSError('simulated disk write failure')
        return real_write_text(path, text)

    monkeypatch.setattr(pfc, 'write_text', flaky_write_text)
    with pytest.raises(OSError, match='simulated disk write failure'):
        pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))['recommendation_revision'] == 0
    assert not list((study_dir / 'fine_checks').glob('design_0000*'))

    # Retry succeeds cleanly!
    rep_retry = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep_retry['recommendation_revision'] == 1
    assert rep_retry['recommended_indices'] == [0]

    # 2. Cancel set right after staged fine_check.json is written (before lock/commit) aborts commit and keeps rev 1.
    cancel_ev = Event()

    def cancel_on_fc_write(path, text):
        res = real_write_text(path, text)
        if Path(path).name == 'fine_check.json':
            cancel_ev.set()
        return res

    monkeypatch.setattr(pfc, 'write_text', cancel_on_fc_write)
    from tm1.run_control.module_ports import CancelledError
    with pytest.raises(CancelledError):
        pfc.verify_parametric_design(
            study_dir, 1, control=RunControl(cancel_check=cancel_ev.is_set), workers=1,
        )
    assert json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))['recommendation_revision'] == 1
    assert '1' not in json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))['fine_checks']

    # 3. output_dir mode: cancel before publish leaves target_dir absent, source untouched, and retry succeeds!
    out_target = tmp_path / 'h5_new_out'
    src_before = {
        p.relative_to(study_dir).as_posix(): p.read_bytes()
        for p in study_dir.rglob('*') if p.is_file() and p.name != '.tm1-study.lock'
    }
    cancel_ev2 = Event()

    def cancel_on_fc_write_2(path, text):
        res = real_write_text(path, text)
        if Path(path).name == 'fine_check.json':
            cancel_ev2.set()
        return res

    monkeypatch.setattr(pfc, 'write_text', cancel_on_fc_write_2)
    with pytest.raises(CancelledError):
        pfc.verify_parametric_design(
            study_dir, 1, output_dir=out_target, control=RunControl(cancel_check=cancel_ev2.is_set), workers=1,
        )
    assert not out_target.exists()
    assert not list(tmp_path.glob('.staging_h5_new_out_*'))

    monkeypatch.setattr(pfc, 'write_text', real_write_text)
    rep_out = pfc.verify_parametric_design(study_dir, 1, output_dir=out_target, workers=1)
    assert out_target.is_dir()
    assert rep_out['recommendation_revision'] == 2
    assert not (out_target / '.tm1-study.lock').exists()
    src_after = {
        p.relative_to(study_dir).as_posix(): p.read_bytes()
        for p in study_dir.rglob('*') if p.is_file() and p.name != '.tm1-study.lock'
    }
    assert src_after == src_before


def test_h6_variable_envelope_and_template_ports_round_to_1mm_while_full_open_skips_ports(tmp_path, monkeypatch):
    """H6: Variable-envelope outer dims and template-derived partial port edges round to 1 mm (centers on 0.5 mm step); full_open skips port rounding."""
    from tm1.applications.optimization.parametric_space import build_parametric_space

    base_cfg = replace(
        _air_3d_config(Nx=52, Ny=24, Nz=9, df_mode='cfd_smooth'),
        geometry=replace(
            _air_3d_config(Nx=52, Ny=24, Nz=9, df_mode='cfd_smooth').geometry,
            L_dom_m=0.182, H_dom_m=0.042, Lz_m=0.042, L_cell_mm=7.0, t_wall_mm=0.6,
        ),
        flags=replace(_air_3d_config(Nx=52, Ny=24, Nz=9).flags, fixed_port_x_cells=None),
    )
    conds = [('C1', base_cfg, 0.011, 0.008)]
    tpl = {
        'kind': 'partial_template',
        'side_B': {
            'dir': 3,
            'in_ctr_frac': 154.0 / 182.0,
            'in_w_frac': 42.0 / 182.0,
            'out_ctr_frac': 28.0 / 182.0,
            'out_w_frac': 42.0 / 182.0,
        },
    }
    space_var = build_parametric_space(
        conds,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'w_frac'),
        bounds=((0.14, 0.24), (0.036, 0.056), (0.036, 0.056), (0.18, 0.28)),
        port_template=tpl,
        arrangement='cross',
        objective_mode='pareto_q_dp',
    )
    # Continuous P-1-like point: L_dom=0.15069 m -> 151 mm, H_dom=0.0554 m -> 55 mm, Lz=0.0556 m -> 56 mm.
    rnd = pfc.round_parametric_design(space_var, [0.15069, 0.0554, 0.0556, 0.271])
    assert rnd['analytic_feasible'] is True
    assert rnd['same_as_raw'] is False
    assert rnd['rounded_params']['L_dom_m'] == pytest.approx(0.151, rel=0.0, abs=1e-15)
    assert rnd['rounded_params']['H_dom_m'] == pytest.approx(0.055, rel=0.0, abs=1e-15)
    assert rnd['rounded_params']['Lz_m'] == pytest.approx(0.056, rel=0.0, abs=1e-15)
    r_space = pfc._space_with_rounded_ports(space_var, rnd)
    cfg_r = r_space.build_condition_configs(rnd['rounded_x_decision'])[0][1]
    # H6 edge rule: BOTH physical port edges are integer millimeters; width is integer mm; center is 0.5 mm step!
    for ctr_m, w_m in (
        (cfg_r.bc_B.in_ctr, cfg_r.bc_B.in_w),
        (cfg_r.bc_B.out_ctr, cfg_r.bc_B.out_w),
    ):
        lo_mm = (ctr_m - 0.5 * w_m) * 1000.0
        hi_mm = (ctr_m + 0.5 * w_m) * 1000.0
        w_mm = w_m * 1000.0
        ctr_mm = ctr_m * 1000.0
        assert abs(lo_mm - round(lo_mm)) < 1e-11
        assert abs(hi_mm - round(hi_mm)) < 1e-11
        assert abs(w_mm - round(w_mm)) < 1e-11
        assert abs(ctr_mm * 2.0 - round(ctr_mm * 2.0)) < 1e-11
    # At L_dom=151 mm and w=41 mm (odd), both edges are integer mm -> centers lie on 0.5 mm steps (127.5, 23.5)!
    assert rnd['rounded_port_lengths_mm']['w_mm'] == 41.0
    assert rnd['rounded_port_lengths_mm']['in_lo_mm'] == 107.0
    assert rnd['rounded_port_lengths_mm']['in_hi_mm'] == 148.0
    assert rnd['rounded_port_lengths_mm']['in_ctr_mm'] == 127.5
    assert rnd['rounded_port_lengths_mm']['out_lo_mm'] == 3.0
    assert rnd['rounded_port_lengths_mm']['out_hi_mm'] == 44.0
    assert rnd['rounded_port_lengths_mm']['out_ctr_mm'] == 23.5

    # End-to-end: coarse rounded, fine, audit, load, CSV, and XLSX all use the exact integer-mm edges!
    study_dir = tmp_path / 'h6_var_study'
    _build_synthetic_study(
        study_dir,
        n_designs=2,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'w_frac'),
        bounds=((0.14, 0.24), (0.036, 0.056), (0.036, 0.056), (0.18, 0.28)),
        port_template=tpl,
        base_cfg=base_cfg,
        conds=conds,
        monkeypatch=monkeypatch,
    )
    seen_edges = []

    def check_ports_fine(conditions, *, output_dir, **kwargs):
        bc = conditions[0][1].bc_B
        seen_edges.append((
            (bc.in_ctr - 0.5 * bc.in_w) * 1000.0,
            (bc.in_ctr + 0.5 * bc.in_w) * 1000.0,
            (bc.out_ctr - 0.5 * bc.out_w) * 1000.0,
            (bc.out_ctr + 0.5 * bc.out_w) * 1000.0,
        ))
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', check_ports_fine)
    rep_h6 = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert len(seen_edges) == 2
    assert seen_edges[0] == seen_edges[1]
    for edge_mm in seen_edges[0]:
        assert abs(edge_mm - round(edge_mm)) < 1e-11
    pfc.audit_fine_check_evidence(study_dir, rep_h6, strict=True)

    # Full-open (P-2) rounds outer dims + cell + wall to steps, with NO port rounding.
    space_full = build_parametric_space(
        [('C1', _air_3d_config(), 0.877528, 1.211560)],
        variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'L_cell_mm', 't_wall_mm'),
        bounds=((0.7, 1.3), (0.35, 0.65), (0.35, 0.65), (5.0, 8.0), (0.3, 0.6)),
        port_template='full_open',
        arrangement='cross',
        objective_mode='pareto_q_dp',
    )
    rnd_full = pfc.round_parametric_design(space_full, [1.0526, 0.6468, 0.6471, 6.26, 0.43])
    assert rnd_full['analytic_feasible'] is True
    assert rnd_full['rounded_port_template'] == {'kind': 'full_open'}
    assert rnd_full['rounded_port_lengths_mm'] is None
    assert rnd_full['rounded_x_decision'] == [1.053, 0.647, 0.647, 6.3, 0.45]


def test_h7_study_wide_auto_budget_never_resets_or_exceeds_5_and_counts_ondemand_separately(tmp_path, monkeypatch):
    """H7: Repeated or resumed automatic runs cap at 5 study-wide; over-limit configs rejected; on-demand separate."""
    for bad in (
        {'k_fine': 4, 'max_extra_after_flips': 0},
        {'k_fine': 3, 'max_extra_after_flips': 3},
        {'k_fine': 3, 'max_extra_after_flips': 2, 'max_fine_checks': 6},
    ):
        with pytest.raises(ValueError):
            pfc.normalize_fine_check_config(bad)

    # 8 mutually non-dominated formal designs that all flip on fine check.
    coarse_specs = {
        i: {'Q_cold': 60000.0 + i * 2000.0, 'dP_A': 10000.0 + i * 1000.0, 'formal': True, 'exploration': False}
        for i in range(8)
    }
    study_dir = tmp_path / 'h7_8flips'
    _build_synthetic_study(study_dir, n_designs=8, coarse_specs=coarse_specs, monkeypatch=monkeypatch)

    def flip_fine(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_coarse = out_p.name.startswith('.staging_coarse_')
        idx = int(out_p.name.split('_')[2])
        sp = coarse_specs[idx]
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        mult = 1.0 if is_coarse else 1.05  # 5% jump -> flip on fine!
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'] * mult, 'Q_cold': sp['Q_cold'] * mult, 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True, policy=pol,
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', flip_fine)
    rep1 = pfc.run_automatic_fine_checks(study_dir, workers=1)
    assert rep1['fine_check_summary']['auto_checks_attempted'] == 5
    assert rep1['recommendation_revision'] == 5

    # Second automatic call MUST NOT reset budget — stays at 5!
    rep2 = pfc.run_automatic_fine_checks(study_dir, workers=1)
    assert rep2['fine_check_summary']['auto_checks_attempted'] == 5
    assert rep2['recommendation_revision'] == 5

    # On-demand check of a remaining design still works and is counted separately!
    unchecked = [i for i in range(8) if str(i) not in rep2['fine_checks']][0]
    rep3 = pfc.verify_parametric_design(study_dir, unchecked, workers=1)
    assert rep3['fine_check_summary']['auto_checks_attempted'] == 5
    assert rep3['fine_check_summary']['on_demand_checks_attempted'] == 1
    assert rep3['fine_check_summary']['total_checked'] == 6
    pfc.audit_fine_check_evidence(study_dir, rep3, strict=True)


def test_m1_pause_and_resume_with_explicit_fine_check_at_0_and_1_designs(tmp_path, monkeypatch):
    """M1: Pausing at 0 or 1 design with fine_check enabled, disabled, or omitted resumes cleanly."""
    from tm1.applications.optimization.multi_condition import PausedRun

    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}

    def ok_batch(conditions, *, output_dir, **kwargs):
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
            real_prepare=True,
        )

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', ok_batch)
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_batch)

    for label, fc_cfg in (
        ('enabled', {'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0}),
        ('disabled', {'enabled': False}),
        ('omitted', None),
    ):
        for pause_after in (0, 1):
            src = tmp_path / f'm1_{label}_{pause_after}_src'
            resumed_dir = tmp_path / f'm1_{label}_{pause_after}_resumed'
            done_count = {'n': 0}

            def counting_batch(conditions, *, output_dir, **kwargs):
                res = ok_batch(conditions, output_dir=output_dir, **kwargs)
                done_count['n'] += 1
                return res

            monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', counting_batch)
            with pytest.raises(PausedRun):
                opt.run_parametric_optimization(
                    conds,
                    output_dir=src,
                    variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
                    bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
                    parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
                    port_template='full_open',
                    arrangement='cross',
                    method='sobol',
                    n_init=2,
                    n_iter=0,
                    seed=7,
                    fine_check=fc_cfg,
                    pause_check=lambda: done_count['n'] >= pause_after,
                    workers=1,
                )
            monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', ok_batch)
            rep = opt.resume_parametric_optimization(src / 'optimization.json', output_dir=resumed_dir, workers=1)
            assert rep['status'] == 'completed'
            if fc_cfg is not None and fc_cfg.get('enabled'):
                assert rep['recommendation_track'] == 'formal'
                assert len(rep['fine_checks']) == 1
            elif fc_cfg is not None and fc_cfg.get('enabled') is False:
                assert rep['recommendation_track'] == 'pending_fine_check'
            else:
                assert rep['recommendation_track'] == 'not_final_checked'


def test_m2_min_mass_and_min_volume_export_rounded_fine_mass_volume_and_params(tmp_path, monkeypatch):
    """M2: min_mass (A2) and min_volume (A1) XLSX recommended sheet and CSV expose rounded fine mass/volume/params."""
    for mode, variables, bounds, obj_col in (
        ('min_mass', ('L_cell_mm', 't_wall_mm'), ((6.0, 8.0), (0.3, 0.6)), 'core_mass_kg'),
        ('min_volume', ('L_dom_m', 'H_dom_m', 'Lz_m'), ((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)), 'envelope_volume_m3'),
    ):
        sdir = tmp_path / f'm2_{mode}'
        _build_synthetic_study(
            sdir, n_designs=2, objective_mode=mode, variables=variables, bounds=bounds, monkeypatch=monkeypatch,
        )

        def ok_fine(conditions, *, output_dir, **kwargs):
            return _write_fake_batch(
                Path(output_dir), conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
                formal=True,
                policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
            )

        monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_fine)
        rep = pfc.run_automatic_fine_checks(sdir, fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0}, workers=1)
        rec_idx = rep['recommended_indices'][0]
        fc = rep['fine_checks'][str(rec_idx)]
        exp_fine_val = fc['fine_objectives'][obj_col]
        exp_raw_val = rep['history'][rec_idx]['objectives'][obj_col]
        assert exp_fine_val != exp_raw_val

        csv_p = tmp_path / f'm2_{mode}.csv'
        xlsx_p = tmp_path / f'm2_{mode}.xlsx'
        export_pareto_data(rep, csv_p, study_dir=sdir)
        export_pareto_data(rep, xlsx_p, study_dir=sdir)

        with csv_p.open(encoding='utf-8-sig', newline='') as f:
            csv_by_id = {int(r['design_id']): r for r in csv.DictReader(f)}
        assert float(csv_by_id[rec_idx][f'fine_{obj_col}']) == pytest.approx(exp_fine_val)
        assert float(csv_by_id[rec_idx][f'recommended_{obj_col}']) == pytest.approx(exp_fine_val)
        assert float(csv_by_id[rec_idx][f'rounded_coarse_{obj_col}']) == pytest.approx(exp_fine_val)

        wb = load_workbook(xlsx_p, read_only=True, data_only=True)
        try:
            rec_rows = list(wb['recommended'].values)
            hdr = list(rec_rows[0])
            row0 = dict(zip(hdr, rec_rows[1]))
            assert float(row0[obj_col]) == pytest.approx(exp_fine_val)
            assert float(row0[f'raw_{obj_col}']) == pytest.approx(exp_raw_val)
            for vname in variables:
                assert float(row0[vname]) == pytest.approx(fc['rounding']['rounded_params'][vname])
                assert float(row0[f'raw_{vname}']) == pytest.approx(rep['history'][rec_idx]['params'][vname])
        finally:
            wb.close()


def test_m4_compromise_knee_tiebreak_and_decimal_half_up_port_rounding():
    """M4: Equidistant compromise knee breaks ties by (m, V, index); independent edge half-up rounds 28.5 mm to 29 mm."""
    from tm1.applications.optimization.parametric_space import build_parametric_space

    history = [
        _make_history_row(0, U=1.0, R=0.25, mass=1.0, vol=0.25, formal=True),
        _make_history_row(1, U=2.0, R=0.50, mass=20.0, vol=0.25, formal=True),
        _make_history_row(2, U=3.0, R=0.75, mass=2.0, vol=0.25, formal=True),
        _make_history_row(3, U=4.0, R=1.00, mass=1.0, vol=0.25, formal=True),
    ]
    selected = pfc.select_representative_points(history, [0, 1, 2, 3], objective_mode='pareto_q_dp', k_target=3)
    assert selected == [0, 3, 2]

    # Single edge exactly on a half step via round_parametric_design on a 100 mm span:
    # raw edges: [9.2 mm, 30.5 mm] -> independent half-up gives [9 mm, 31 mm] (width 22 mm, center 20.0 mm).
    base_cfg = replace(
        _air_3d_config(Nx=52, Ny=24, Nz=9, df_mode='cfd_smooth'),
        geometry=replace(
            _air_3d_config(Nx=52, Ny=24, Nz=9, df_mode='cfd_smooth').geometry,
            L_dom_m=0.100, H_dom_m=0.042, Lz_m=0.042, L_cell_mm=7.0, t_wall_mm=0.6,
        ),
        flags=replace(_air_3d_config(Nx=52, Ny=24, Nz=9).flags, fixed_port_x_cells=None),
    )
    space = build_parametric_space(
        [('C1', base_cfg, 0.011, 0.025)],
        variables=('L_cell_mm', 't_wall_mm', 'w_frac', 'in_ctr_frac', 'out_ctr_frac'),
        bounds=((5.0, 8.0), (0.3, 0.6), (0.15, 0.35), (0.12, 0.45), (0.55, 0.88)),
        port_template={'kind': 'partial_template', 'side_B': {'dir': 3}},
        arrangement='cross',
        objective_mode='pareto_q_dp',
    )
    rnd = pfc.round_parametric_design(space, [7.0, 0.6, 0.213, 0.1985, 0.6985])
    assert rnd['analytic_feasible'] is True
    pl = rnd['rounded_port_lengths_mm']
    assert pl['in_lo_mm'] == 9.0 and pl['in_hi_mm'] == 31.0
    assert pl['out_lo_mm'] == 59.0 and pl['out_hi_mm'] == 81.0
    assert pl['w_mm'] == 22.0
    assert pl['in_ctr_mm'] == 20.0 and pl['out_ctr_mm'] == 70.0


# ---------------------------------------------------------------------------
# 6. Astra r2 regression tests (every test fails on c9f0770d)
# ---------------------------------------------------------------------------


def test_r2_h6_port_edge_rounding_all_modes_sides_axes_bounds_load_and_export(tmp_path, monkeypatch):
    """H6 (r2): Both physical port edges round to 1 mm in fixed & variable modes, both sides, inlet/outlet, z-axis, load/CSV/XLSX."""
    from tm1.applications.optimization.parametric_space import build_parametric_space

    base_cfg = replace(
        _air_3d_config(Nx=52, Ny=24, Nz=9, df_mode='cfd_smooth'),
        geometry=replace(
            _air_3d_config(Nx=52, Ny=24, Nz=9, df_mode='cfd_smooth').geometry,
            L_dom_m=0.182, H_dom_m=0.042, Lz_m=0.042, L_cell_mm=7.0, t_wall_mm=0.6,
        ),
        flags=replace(_air_3d_config(Nx=52, Ny=24, Nz=9).flags, fixed_port_x_cells=None),
    )
    conds = [('C1', base_cfg, 0.011, 0.045)]
    tpl_both = {
        'kind': 'partial_template',
        'side_A': {
            'dir': 0,
            'in_ctr_frac': 0.5,
            'in_w_frac': 33.4 / 42.0,
            'out_ctr_frac': 0.5,
            'out_w_frac': 33.4 / 42.0,
            'in_z_ctr_frac': 0.5,
            'in_z_w_frac': 27.4 / 42.0,
            'out_z_ctr_frac': 0.5,
            'out_z_w_frac': 27.4 / 42.0,
        },
        'side_B': {
            'dir': 3,
            'in_ctr_frac': 154.0 / 182.0,
            'in_w_frac': 42.0 / 182.0,
            'out_ctr_frac': 28.0 / 182.0,
            'out_w_frac': 42.0 / 182.0,
        },
    }

    # 1. Fixed envelope with active port vars: odd width 41 mm gives integer edges and 0.5 mm center!
    space_fix = build_parametric_space(
        conds,
        variables=('L_cell_mm', 't_wall_mm', 'w_frac', 'in_ctr_frac', 'out_ctr_frac'),
        bounds=((6.0, 8.0), (0.3, 0.6), (0.18, 0.28), (0.65, 0.85), (0.15, 0.28)),
        port_template=tpl_both,
        arrangement='cross',
        objective_mode='pareto_q_dp',
    )
    rnd_fix = pfc.round_parametric_design(space_fix, [7.0, 0.6, 41.0 / 182.0, 150.5 / 182.0, 31.5 / 182.0])
    assert rnd_fix['analytic_feasible'] is True
    assert rnd_fix['rounded_port_lengths_mm']['w_mm'] == 41.0
    assert rnd_fix['rounded_port_lengths_mm']['in_lo_mm'] == 130.0
    assert rnd_fix['rounded_port_lengths_mm']['in_hi_mm'] == 171.0
    assert rnd_fix['rounded_port_lengths_mm']['in_ctr_mm'] == 150.5
    assert rnd_fix['rounded_port_lengths_mm']['out_lo_mm'] == 11.0
    assert rnd_fix['rounded_port_lengths_mm']['out_hi_mm'] == 52.0
    assert rnd_fix['rounded_port_lengths_mm']['out_ctr_mm'] == 31.5
    # Side A c1 and secondary z-axis edges are ALSO exact integer mm!
    sa_mm = rnd_fix['rounded_port_lengths_mm']['side_A']
    for k in ('in_lo_mm', 'in_hi_mm', 'out_lo_mm', 'out_hi_mm', 'in_z_lo_mm', 'in_z_hi_mm', 'out_z_lo_mm', 'out_z_hi_mm'):
        assert abs(sa_mm[k] - round(sa_mm[k])) < 1e-11
    # Actual built ComputeConfig edges match on both sides, inlet/outlet, c1 & z!
    cfg_fix = pfc._space_with_rounded_ports(space_fix, rnd_fix).build_condition_configs(rnd_fix['rounded_x_decision'])[0][1]
    for bc in (cfg_fix.bc_A, cfg_fix.bc_B):
        for ctr_m, w_m in ((bc.in_ctr, bc.in_w), (bc.out_ctr, bc.out_w), (bc.in_z_ctr, bc.in_z_w), (bc.out_z_ctr, bc.out_z_w)):
            lo_mm = (ctr_m - 0.5 * w_m) * 1000.0
            hi_mm = (ctr_m + 0.5 * w_m) * 1000.0
            assert abs(lo_mm - round(lo_mm)) < 1e-10
            assert abs(hi_mm - round(hi_mm)) < 1e-10

    # 2. Half-step tie-break and box-end no-solution check.
    e_lo, e_hi, _, _, ok = pfc._round_single_port_edges_mm(20.0 / 100.0, 21.0 / 100.0, 0.1)
    assert ok and (e_lo, e_hi) == (10, 31)  # raw edges 9.5, 30.5 -> half-up to 10, 31
    _, _, _, _, ok_empty = pfc._round_single_port_edges_mm(
        0.5, 0.205, 0.1, w_bounds=(0.202, 0.208),
    )
    assert ok_empty is False

    # 3. End-to-end variable-envelope study: coarse rounded, fine, audit, load_design, CSV, XLSX all preserve exact integer edges!
    study_dir = tmp_path / 'r2_h6_e2e'
    _build_synthetic_study(
        study_dir,
        n_designs=2,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'w_frac'),
        bounds=((0.14, 0.24), (0.036, 0.056), (0.036, 0.056), (0.18, 0.28)),
        port_template=tpl_both,
        base_cfg=base_cfg,
        conds=conds,
        monkeypatch=monkeypatch,
    )

    def ok_batch(conditions, *, output_dir, **kwargs):
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
            real_prepare=True,
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_batch)
    rep = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep['recommended_indices'] == [0]
    pfc.audit_fine_check_evidence(study_dir, rep, strict=True)
    for grid_kind in ('coarse', 'fine'):
        loaded = job_mod.load_design(study_dir, 0, base_cfg.to_dict(), condition_id='C1', grid=grid_kind)
        cfg_l = ComputeConfig.from_dict(loaded['config'], prepared_grid=True)
        for bc in (cfg_l.bc_A, cfg_l.bc_B):
            for ctr_m, w_m in ((bc.in_ctr, bc.in_w), (bc.out_ctr, bc.out_w), (bc.in_z_ctr, bc.in_z_w), (bc.out_z_ctr, bc.out_z_w)):
                lo_mm = (ctr_m - 0.5 * w_m) * 1000.0
                hi_mm = (ctr_m + 0.5 * w_m) * 1000.0
                assert abs(lo_mm - round(lo_mm)) < 1e-10
                assert abs(hi_mm - round(hi_mm)) < 1e-10
    csv_p = tmp_path / 'r2_h6.csv'
    xlsx_p = tmp_path / 'r2_h6.xlsx'
    export_pareto_data(rep, csv_p, study_dir=study_dir)
    export_pareto_data(rep, xlsx_p, study_dir=study_dir)
    with csv_p.open(encoding='utf-8-sig', newline='') as f:
        csv_row = {int(r['design_id']): r for r in csv.DictReader(f)}[0]
    pl = json.loads(csv_row['rounded_port_lengths_mm_json'])
    for k in ('in_lo_mm', 'in_hi_mm', 'out_lo_mm', 'out_hi_mm'):
        assert abs(pl[k] - round(pl[k])) < 1e-10
    wb = load_workbook(xlsx_p, read_only=True, data_only=True)
    try:
        rec_rows = list(wb['recommended'].values)
        rec_map = dict(zip(rec_rows[0], rec_rows[1]))
        pl_x = json.loads(rec_map['rounded_port_lengths_mm_json'])
        assert pl_x == pl
    finally:
        wb.close()


def test_r2_h7_budget_shrink_rejected_before_write_and_commit_recheck(tmp_path, monkeypatch):
    """H7 (r2): Shrinking auto budget below recorded checks fails under lock without corrupting report; commit rechecks config."""
    study_dir = tmp_path / 'r2_h7_study'
    coarse_specs = {
        i: {'Q_cold': 60000.0 + i * 2000.0, 'dP_A': 14000.0 + i * 3000.0, 'formal': True, 'exploration': False}
        for i in range(4)
    }
    _build_synthetic_study(study_dir, n_designs=4, coarse_specs=coarse_specs, monkeypatch=monkeypatch)

    def ok_batch(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        idx = int(out_p.name.split('_')[2])
        sp = coarse_specs[idx]
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_batch)
    # Run auto with k_fine=2, max_extra=0 -> commits 2 auto checks.
    rep2 = pfc.run_automatic_fine_checks(
        study_dir, fine_check={'enabled': True, 'k_fine': 2, 'max_extra_after_flips': 0}, workers=1,
    )
    assert rep2['fine_check_summary']['auto_checks_attempted'] == 2
    assert rep2['fine_check_config']['k_fine'] == 2

    # Shrinking to (1, 0) MUST raise FineCheckBudgetConflictError BEFORE modifying optimization.json or fine_checks/!
    before_bytes = (study_dir / 'optimization.json').read_bytes()
    before_fc_dirs = sorted(p.name for p in (study_dir / 'fine_checks').iterdir())
    with pytest.raises(pfc.FineCheckBudgetConflictError, match='smaller than already recorded'):
        pfc.run_automatic_fine_checks(
            study_dir, fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0}, workers=1,
        )
    assert (study_dir / 'optimization.json').read_bytes() == before_bytes
    assert sorted(p.name for p in (study_dir / 'fine_checks').iterdir()) == before_fc_dirs
    # Report remains cleanly re-openable and auto (3, 0) continues to 3!
    reopened = read_record(study_dir / 'optimization.json')
    assert reopened['body']['fine_check_config']['k_fine'] == 2
    assert reopened['body']['recommendation_revision'] == rep2['recommendation_revision']
    assert reopened['body']['fine_check_summary']['auto_checks_attempted'] == 2
    rep3 = pfc.run_automatic_fine_checks(
        study_dir, fine_check={'enabled': True, 'k_fine': 3, 'max_extra_after_flips': 0}, workers=1,
    )
    assert rep3['fine_check_summary']['auto_checks_attempted'] == 3

    # Commit-time recheck: concurrent fine_check_config change while solving must raise StaleRecommendationError!
    study_c = tmp_path / 'r2_h7_commit_recheck'
    _build_synthetic_study(study_c, n_designs=3, coarse_specs=coarse_specs, monkeypatch=monkeypatch)
    mutated = {'done': False}

    def ok_batch_with_cfg_race(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        idx = int(out_p.name.split('_')[2])
        sp = coarse_specs[idx]
        if not mutated['done'] and not out_p.name.startswith('.staging_coarse_'):
            mutated['done'] = True
            opt_p = study_c / 'optimization.json'
            doc = json.loads(opt_p.read_text(encoding='utf-8'))
            doc['fine_check_config']['k_fine'] = 2
            doc['fine_check_config']['max_fine_checks'] = 2
            doc['fine_check_summary']['auto_budget_target'] = 2
            doc['fine_check_summary']['auto_budget_max'] = 2
            opt_p.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_batch_with_cfg_race)
    with pytest.raises(pfc.StaleRecommendationError, match='fine_check_config changed'):
        pfc.run_automatic_fine_checks(
            study_c, fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0}, workers=1,
        )
    after_race = json.loads((study_c / 'optimization.json').read_text(encoding='utf-8'))
    assert after_race['recommendation_revision'] == 0
    assert after_race['fine_checks'] == {}
    assert after_race['fine_check_summary']['auto_checks_attempted'] == 0
    assert not (study_c / 'fine_checks').exists() or list((study_c / 'fine_checks').iterdir()) == []


def test_r2_h4_optimistic_revision_conflict_keeps_completed_study_valid(tmp_path, monkeypatch):
    """H4 (r2): On-demand commit during built-in auto stops auto cleanly without marking study failed; next verify succeeds."""
    study_dir = tmp_path / 'r2_h4_study'
    coarse_specs = {
        0: {'Q_cold': 62000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
        1: {'Q_cold': 68000.0, 'dP_A': 16000.0, 'formal': True, 'exploration': False},
    }
    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}

    def coarse_eval(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        sp = coarse_specs[idx]
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    injected = {'done': False}

    def fine_eval_with_race(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        idx = int(out_p.name.split('_')[2])
        sp = coarse_specs[idx]
        if not injected['done'] and idx == 0:
            injected['done'] = True
            # Concurrent on-demand commit of design 1 advances revision 0 -> 1 before auto commits design 0!
            pfc.verify_parametric_design(study_dir, 1, workers=1)
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', coarse_eval)
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', fine_eval_with_race)
    rep = opt.run_parametric_optimization(
        conds,
        output_dir=study_dir,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open',
        arrangement='cross',
        method='sobol',
        n_init=2,
        n_iter=0,
        seed=7,
        fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0},
        workers=1,
    )
    assert injected['done'] is True
    assert rep['status'] == 'completed'
    assert rep['stage'] == 'finished'
    assert rep['stop_reason'] is None
    assert rep['recommendation_revision'] == 1
    assert rep['recommended_indices'] == [1]
    pfc.audit_fine_check_evidence(study_dir, rep, strict=True)

    # Subsequent on-demand check of design 0 succeeds cleanly to revision 2!
    rep2 = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep2['recommendation_revision'] == 2
    assert rep2['recommended_indices'] == [0, 1]
    pfc.audit_fine_check_evidence(study_dir, rep2, strict=True)


def test_r2_h2_evidence_conflicts_case_h5_flows_cancelled_corrupt_metrics_and_stale_spec(tmp_path, monkeypatch):
    """H2 (r2): Reject conflicting acceptance/claims, positive low-Re formal, missing case.h5, flow tamper, cancelled fine, corrupt metrics, stale spec."""
    study_dir = tmp_path / 'r2_h2_study'
    _build_synthetic_study(study_dir, n_designs=2, monkeypatch=monkeypatch)
    b0_path = study_dir / 'design_0000' / 'batch.json'
    orig_b0 = b0_path.read_text(encoding='utf-8')
    opt_rec = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))

    # 1. Positive low-Re heat share with missing cached eligibility and clean claims -> MUST raise, never formal!
    bad = json.loads(orig_b0)
    bad['conditions'][0].pop('eligibility', None)
    bad['conditions'][0]['acceptance']['low_re_corners'] = {
        'passed': True,
        'max_heat_share': 1.0,
        'sides': {'A': {'heat_share': 0.0}, 'B': {'heat_share': 0.02}},
        'outside_checks': [],
    }
    b0_path.write_text(json.dumps(bad, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(pfc.FineCheckEvidenceError, match='low-Re|low_re_corners|formal'):
        pfc.audit_fine_check_evidence(study_dir, opt_rec, strict=True)

    # 2. Empty claims={} -> rejected!
    bad2 = json.loads(orig_b0)
    bad2['conditions'][0]['claims'] = {}
    b0_path.write_text(json.dumps(bad2, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(pfc.FineCheckEvidenceError, match='claims'):
        pfc.audit_fine_check_evidence(study_dir, opt_rec, strict=True)

    # 3. Tampered result-row mass_flow_A_kg_s=777 -> rejected!
    bad3 = json.loads(orig_b0)
    bad3['conditions'][0]['mass_flow_A_kg_s'] = 777.0
    b0_path.write_text(json.dumps(bad3, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(pfc.FineCheckEvidenceError, match='mass_flow_A_kg_s'):
        pfc.audit_fine_check_evidence(study_dir, opt_rec, strict=True)
    b0_path.write_text(orig_b0, encoding='utf-8')

    # 4. Missing case.h5 sibling payload -> rejected!
    h5_path = study_dir / 'design_0000' / 'condition_001' / 'case.h5'
    h5_backup = h5_path.read_bytes()
    h5_path.unlink()
    with pytest.raises(pfc.FineCheckEvidenceError, match='HDF5|case'):
        pfc.audit_fine_check_evidence(study_dir, opt_rec, strict=True)
    h5_path.write_bytes(h5_backup)

    # 5. Cancelled fine batch (all conditions completed, batch.status='cancelled') -> rejected without publish/budget use!
    def cancelled_fine(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        res = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )
        if not out_p.name.startswith('.staging_coarse_'):
            bp = out_p / 'batch.json'
            bd = json.loads(bp.read_text(encoding='utf-8'))
            bd['status'] = 'cancelled'
            bp.write_text(json.dumps(bd, indent=2) + '\n', encoding='utf-8')
        return res

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', cancelled_fine)
    with pytest.raises(pfc.FineCheckEvidenceError, match='completed'):
        pfc.run_automatic_fine_checks(study_dir, fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0}, workers=1)
    assert json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))['fine_checks'] == {}

    # 6. Qualification-failed fine row with corrupt metrics.json={} -> FineCheckEvidenceError, no publish or budget use!
    def corrupt_qual_fail(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        res = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=False if not out_p.name.startswith('.staging_coarse_') else True,
            fail_stage='qualification' if not out_p.name.startswith('.staging_coarse_') else None,
            fail_kind='applicability' if not out_p.name.startswith('.staging_coarse_') else None,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )
        if not out_p.name.startswith('.staging_coarse_'):
            (out_p / 'condition_001' / 'run' / 'metrics.json').write_text('{}\n', encoding='utf-8')
        return res

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', corrupt_qual_fail)
    with pytest.raises(pfc.FineCheckEvidenceError, match='corrupt metrics'):
        pfc.run_automatic_fine_checks(study_dir, fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0}, workers=1)
    assert json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))['fine_checks'] == {}

    # 7. Stale T_out_B definition_version -> FineCheckEvidenceError (NOT a flip!), no publish or budget use!
    def stale_spec_fine(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        res = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )
        if not out_p.name.startswith('.staging_coarse_'):
            mp = out_p / 'condition_001' / 'run' / 'metrics.json'
            md = json.loads(mp.read_text(encoding='utf-8'))
            md['metrics']['T_out_B']['spec']['definition_version'] = 'stale_v0'
            mp.write_text(json.dumps(md, indent=2) + '\n', encoding='utf-8')
        return res

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', stale_spec_fine)
    with pytest.raises(pfc.FineCheckEvidenceError, match='T_out_B.*spec|definition'):
        pfc.run_automatic_fine_checks(study_dir, fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0}, workers=1)
    assert json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))['fine_checks'] == {}


def test_r2_h3_proposal_sequence_counts_objective_mode_and_revisions(tmp_path, monkeypatch):
    """H3 (r2): Reject cloned row, truncated history, tampered objective_mode, bad revisions, label_zh, condition_eligibility, constraint_checks."""
    study_dir = tmp_path / 'r2_h3_study'
    _build_synthetic_study(study_dir, n_designs=2, monkeypatch=monkeypatch)

    def ok_batch(conditions, *, output_dir, **kwargs):
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
            real_prepare=True,
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_batch)
    rep = pfc.verify_parametric_design(study_dir, 0, workers=1)

    # 1. Cloned row: copy row 1's directory & x_decision into row 0 -> rejected!
    t_clone = deepcopy(rep)
    t_clone['history'][0]['directory'] = 'design_0001'
    t_clone['history'][0]['x_decision'] = deepcopy(rep['history'][1]['x_decision'])
    t_clone['history'][0]['params'] = deepcopy(rep['history'][1]['params'])
    with pytest.raises(pfc.FineCheckEvidenceError, match='directory|proposal sequence'):
        pfc.audit_fine_check_evidence(study_dir, t_clone, strict=True)

    # 2. Truncated history without legal early stop -> rejected!
    t_trunc = deepcopy(rep)
    t_trunc['history'] = [deepcopy(rep['history'][0])]
    t_trunc['n_evaluated'] = 1
    t_trunc['n_usable'] = 1
    t_trunc['n_feasible'] = 1
    t_trunc['n_coarse_formal'] = 1
    with pytest.raises(pfc.FineCheckEvidenceError, match='design_budget|early stop'):
        pfc.audit_fine_check_evidence(study_dir, t_trunc, strict=True)

    # 3. Tampered top-level objective_mode vs nested parametric_requirements.objective_mode -> rejected!
    t_mode = deepcopy(rep)
    t_mode['objective_mode'] = 'min_volume'
    with pytest.raises(pfc.FineCheckEvidenceError, match='objective_mode'):
        pfc.audit_fine_check_evidence(study_dir, t_mode, strict=True)

    # 4. Tampered recommendation_revision and published_revision -> rejected!
    t_rev = deepcopy(rep)
    t_rev['recommendation_revision'] = 0
    with pytest.raises(pfc.FineCheckEvidenceError, match='recommendation_revision'):
        pfc.audit_fine_check_evidence(study_dir, t_rev, strict=True)

    t_pub = deepcopy(rep)
    t_pub['fine_checks']['0']['published_revision'] = 5
    with pytest.raises(pfc.FineCheckEvidenceError, match='published_revision'):
        pfc.audit_fine_check_evidence(study_dir, t_pub, strict=True)

    # 5. Tampered recommendation_label_zh, condition_eligibility, and constraint_checks -> rejected!
    t_lbl = deepcopy(rep)
    t_lbl['recommendation_label_zh'] = '假推荐'
    with pytest.raises(pfc.FineCheckEvidenceError, match='recommendation_label_zh'):
        pfc.audit_fine_check_evidence(study_dir, t_lbl, strict=True)

    t_ce = deepcopy(rep)
    t_ce['history'][0]['condition_eligibility']['C1']['formal_eligible'] = False
    with pytest.raises(pfc.FineCheckEvidenceError, match='condition_eligibility'):
        pfc.audit_fine_check_evidence(study_dir, t_ce, strict=True)

    t_cc = deepcopy(rep)
    t_cc['history'][0]['constraint_checks']['C1']['Q_W'] = 999999.0
    with pytest.raises(pfc.FineCheckEvidenceError, match='constraint_checks'):
        pfc.audit_fine_check_evidence(study_dir, t_cc, strict=True)


def test_r2_h3_export_requires_study_dir_audits_disk_and_keeps_d1_unchanged(tmp_path, monkeypatch):
    """H3-export (r2): Parametric export requires study_dir and audits disk; legacy optimization_v1 export stays unchanged."""
    study_dir = tmp_path / 'r2_h3_exp'
    _build_synthetic_study(study_dir, n_designs=2, monkeypatch=monkeypatch)
    rep = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))

    # Omitting study_dir on optimization_parametric_v1 MUST raise ValueError for both CSV and XLSX.
    with pytest.raises(ValueError, match='study_dir'):
        export_pareto_data(rep, tmp_path / 'no_dir.csv')
    with pytest.raises(ValueError, match='study_dir'):
        export_pareto_data(rep, tmp_path / 'no_dir.xlsx')

    # Tampering disk metrics.json after save is caught by export_pareto_data(..., study_dir=study_dir).
    mp = study_dir / 'design_0000' / 'condition_001' / 'run' / 'metrics.json'
    orig_m = mp.read_bytes()
    mp.write_text('{}\n', encoding='utf-8')
    with pytest.raises(pfc.FineCheckEvidenceError):
        export_pareto_data(rep, tmp_path / 'bad_disk.csv', study_dir=study_dir)
    mp.write_bytes(orig_m)

    # Legacy D1 optimization_v1 call without study_dir still works completely unchanged!
    d1_report = {
        'format': 'optimization_v1',
        'status': 'completed',
        'method': 'qlognehvi',
        'dimension': 2,
        'pareto_indices': [0],
        'history': [
            {
                'index': 0,
                'status': 'completed',
                'directory': 'design_0000',
                'objectives': {'pressure_ratio': 0.92, 'heat_gain_percent': 8.5},
            },
        ],
    }
    d1_csv = tmp_path / 'd1_legacy.csv'
    d1_res = export_pareto_data(d1_report, d1_csv)
    assert d1_res == {'n_usable': 1, 'n_pareto': 1}


def test_r2_m4_decimal_narrow_box_endpoints():
    """M4 (r2/r3): round_parametric_design handles exact Decimal box endpoints and rejects boxes with no integer-mm edge pair."""
    from tm1.applications.optimization.parametric_space import build_parametric_space

    base_cfg = replace(
        _air_3d_config(Nx=52, Ny=24, Nz=9, df_mode='cfd_smooth'),
        geometry=replace(
            _air_3d_config(Nx=52, Ny=24, Nz=9, df_mode='cfd_smooth').geometry,
            L_dom_m=0.200, H_dom_m=0.042, Lz_m=0.042, L_cell_mm=7.0, t_wall_mm=0.6,
        ),
        flags=replace(_air_3d_config(Nx=52, Ny=24, Nz=9).flags, fixed_port_x_cells=None),
    )

    def _make_space(w_bounds: tuple[float, float]):
        return build_parametric_space(
            [('C1', base_cfg, 0.011, 0.045)],
            variables=('L_cell_mm', 't_wall_mm', 'w_frac', 'in_ctr_frac', 'out_ctr_frac'),
            bounds=((5.0, 8.0), (0.3, 0.6), w_bounds, (0.15, 0.40), (0.60, 0.85)),
            port_template={'kind': 'partial_template', 'side_B': {'dir': 3}},
            arrangement='cross',
            objective_mode='pareto_q_dp',
        )

    # Lower endpoint [0.2, 0.201] on 200 mm span -> 40 mm fits at exact lower bound 0.2.
    rnd_lo = pfc.round_parametric_design(_make_space((0.2, 0.201)), [7.0, 0.6, 0.2005, 0.25, 0.75])
    assert rnd_lo['analytic_feasible'] is True
    assert rnd_lo['rounded_port_lengths_mm']['w_mm'] == 40.0
    assert rnd_lo['rounded_params']['w_frac'] == pytest.approx(0.2, rel=0.0, abs=1e-15)

    # Upper endpoint [0.199, 0.2] on 200 mm span -> 40 mm fits at exact upper bound 0.2.
    rnd_hi = pfc.round_parametric_design(_make_space((0.199, 0.2)), [7.0, 0.6, 0.1995, 0.25, 0.75])
    assert rnd_hi['analytic_feasible'] is True
    assert rnd_hi['rounded_port_lengths_mm']['w_mm'] == 40.0
    assert rnd_hi['rounded_params']['w_frac'] == pytest.approx(0.2, rel=0.0, abs=1e-15)

    # Empty box [0.201, 0.202] -> 40.2..40.4 mm has NO integer-mm width -> analytic reject!
    rnd_empty = pfc.round_parametric_design(_make_space((0.201, 0.202)), [7.0, 0.6, 0.2015, 0.25, 0.75])
    assert rnd_empty['analytic_feasible'] is False
    assert any('bound' in str(r) or 'integer' in str(r) or 'box' in str(r) for r in rnd_empty['analytic_reasons'])


def test_r2_m2_fatal_error_study_with_status_error_row_reopens_cleanly(tmp_path, monkeypatch):
    """Medium 2 (r2): Fatal-error study with status='error' row reopens as diagnostic via read_record and is excluded from recommendations."""
    study_dir = tmp_path / 'r2_fatal_error_study'
    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}

    def fatal_on_second(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        if idx == 1:
            raise OSError('simulated disk I/O fatal error')
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', fatal_on_second)
    with pytest.raises(OSError, match='simulated disk I/O'):
        opt.run_parametric_optimization(
            conds,
            output_dir=study_dir,
            variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            port_template='full_open',
            arrangement='cross',
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=7,
            workers=1,
        )

    reopened = read_record(study_dir / 'optimization.json')
    assert reopened['body']['status'] == 'failed'
    assert reopened['body']['stop_reason'] == 'fatal_error'
    assert reopened['body']['history'][1]['status'] == 'error'
    assert reopened['body']['recommended_indices'] == []

    # Forging objectives onto a status='error' row MUST still fail audit.
    tampered = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
    tampered['history'][1]['objectives'] = deepcopy(tampered['history'][0]['objectives'])
    with pytest.raises(pfc.FineCheckEvidenceError, match='fatal error'):
        pfc.audit_fine_check_evidence(study_dir, tampered, strict=True, allow_incomplete_study=True)


def test_r2_m1_pause_during_builtin_fine_check_honored_and_resumable(tmp_path, monkeypatch):
    """Medium 3 (r2): Built-in stage='fine_check' honors pause cleanly and resumes within remaining auto budget; standalone fine_check stays cancel-only."""
    from tm1.applications.optimization.multi_condition import PausedRun
    from tm1.applications.worker.job_store import supported_actions

    assert 'pause' in supported_actions('optimization.study', {})
    assert 'pause' in supported_actions('optimization.resume', {})
    assert 'pause' in supported_actions('optimization.repeat', {})
    assert 'pause' not in supported_actions('optimization.fine_check', {})
    assert 'cancel' in supported_actions('optimization.fine_check', {})

    study_dir = tmp_path / 'r2_m1_pause_fc'
    resume_dir = tmp_path / 'r2_m1_resume_fc'
    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}
    coarse_specs = {
        0: {'Q_cold': 62000.0, 'dP_A': 12000.0},
        1: {'Q_cold': 68000.0, 'dP_A': 16000.0},
    }

    def coarse_eval(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        sp = coarse_specs[idx]
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    pause_flag = {'paused': False}
    fine_stages_seen: list[str] = []

    def fine_eval(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = out_p.name.startswith('.staging_coarse_')
        idx = int(out_p.name.split('_')[2])
        sp = coarse_specs[idx]
        fine_stages_seen.append(('rc' if is_rc else 'fine') + f':{idx}')
        res = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )
        # Trigger pause right after rounded-coarse of the second design -> fine solve of second design MUST NOT run!
        if is_rc and len([s for s in fine_stages_seen if s.startswith('fine:')]) == 1:
            pause_flag['paused'] = True
        return res

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', coarse_eval)
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', fine_eval)

    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=study_dir,
            variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            port_template='full_open',
            arrangement='cross',
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=7,
            fine_check={'enabled': True, 'k_fine': 2, 'max_extra_after_flips': 0},
            pause_check=lambda: pause_flag['paused'],
            workers=1,
        )

    # First fine check was committed; second fine solve was skipped due to pause!
    paused_rep = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
    assert paused_rep['status'] == 'paused'
    assert paused_rep['stage'] == 'fine_check'
    assert len(paused_rep['fine_checks']) == 1
    assert len([s for s in fine_stages_seen if s.startswith('fine:')]) == 1

    # Resume finishes the remaining 1 automatic fine check cleanly without exceeding k_fine=2!
    pause_flag['paused'] = False
    resumed = opt.resume_parametric_optimization(
        study_dir / 'optimization.json',
        output_dir=resume_dir,
        workers=1,
    )
    assert resumed['status'] == 'completed'
    assert resumed['stage'] == 'finished'
    assert resumed['fine_check_summary']['auto_checks_attempted'] == 2
    assert resumed['recommendation_revision'] == 2
    assert len(resumed['recommended_indices']) == 2
    pfc.audit_fine_check_evidence(resume_dir, resumed, strict=True)


# ---------------------------------------------------------------------------
# 7. Astra r3 regression tests (every test fails on 5d6189cc)
# ---------------------------------------------------------------------------


def _write_valid_test_result_h5(case: CaseData, path: Path, result_id: str) -> None:
    """Write a minimal valid FieldResult HDF5 file matching case_id and 3D grid."""
    from tm1.data_types.field_result import FieldResult, SCHEMA_VERSION
    from tm1.file_io.result_io import save_result

    nx = len(case.grid['dx'])
    ny = len(case.grid['dy'])
    nz = len(case.grid['dz'])
    arr = np.full((nx, ny, nz), 350.0, dtype=np.float64)
    res = FieldResult(
        result_id=result_id,
        case_id=case.case_id,
        backend_id='full_3d',
        schema_version=SCHEMA_VERSION,
        backend_version='test',
        grid=dict(case.grid),
        fields={'T_fA': arr},
        field_metadata={'T_fA': {'unit': 'K', 'axes': ('x', 'y', 'z'), 'location': 'cell', 'state': 'available'}},
        run_status={'execution': 'completed', 'converged': True, 'stage': 'full_solve'},
        metadata={'design_fields': {}},
        model_refs=(),
    )
    save_result(res, path)


def test_r3_h2a_case_config_flows_duplicate_inputs_and_corrupt_results_h5(tmp_path, monkeypatch):
    """H2-A (r3): Unified case check rejects swapped CaseData config, missing/drifted flows, duplicate inputs, and corrupt results.h5."""
    study_dir = tmp_path / 'r3_h2a_study'
    coarse_specs = {
        0: {'Q_cold': 62000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
        1: {'Q_cold': 68000.0, 'dP_A': 16000.0, 'formal': True, 'exploration': False},
    }
    _build_synthetic_study(study_dir, n_designs=2, coarse_specs=coarse_specs, monkeypatch=monkeypatch)
    before_bytes = (study_dir / 'optimization.json').read_bytes()

    def _assert_untouched():
        assert (study_dir / 'optimization.json').read_bytes() == before_bytes
        reopened = read_record(study_dir / 'optimization.json')
        assert reopened['body']['recommendation_revision'] == 0
        assert reopened['body']['fine_check_summary']['auto_checks_attempted'] == 0
        assert reopened['body']['fine_check_summary']['on_demand_checks_attempted'] == 0

    def _make_tampered_batch(tamper_mode: str):
        def _batch(conditions, *, output_dir, **kwargs):
            out_p = Path(output_dir)
            is_fine = not out_p.name.startswith('.staging_coarse_')
            res = _write_fake_batch(
                out_p, conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
                formal=True,
                policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
            )
            if not is_fine:
                return res
            cid, cfg, ma, mb = conditions[0]
            if tamper_mode == 'swapped_case_L_cell':
                alt_cfg = replace(cfg, geometry=replace(cfg.geometry, L_cell_mm=6.5))
                alt_case = _prepare_cached_case(alt_cfg, float(ma), float(mb), f'batch:{cid}')
                save_case(alt_case, out_p / 'condition_001' / 'case.yaml')
            elif tamper_mode == 'missing_mass_flow_B':
                bp = out_p / 'batch.json'
                doc = json.loads(bp.read_text(encoding='utf-8'))
                doc['conditions'][0].pop('mass_flow_B_kg_s', None)
                bp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
            elif tamper_mode == 'drifted_mass_flow_B':
                bp = out_p / 'batch.json'
                doc = json.loads(bp.read_text(encoding='utf-8'))
                doc['conditions'][0]['mass_flow_B_kg_s'] = float(mb) * (1.0 + 1e-13)
                bp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
            elif tamper_mode == 'duplicate_batch_input':
                ip = out_p / 'batch-input.json'
                items = json.loads(ip.read_text(encoding='utf-8'))
                alt = deepcopy(items[0])
                alt['config']['geometry']['L_cell_mm'] = 6.5
                items.insert(0, alt)
                ip.write_text(json.dumps(items, indent=2) + '\n', encoding='utf-8')
            elif tamper_mode == 'corrupt_results_h5':
                res_p = out_p / 'condition_001' / 'run' / 'results.h5'
                res_p.write_bytes(b'broken-hdf5-bytes')
                bp = out_p / 'batch.json'
                doc = json.loads(bp.read_text(encoding='utf-8'))
                doc['conditions'][0]['result_file'] = 'condition_001/run/results.h5'
                bp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
            return res
        return _batch

    for mode, pattern in (
        ('swapped_case_L_cell', 'saved case configuration|config_snapshot'),
        ('missing_mass_flow_B', 'mass_flow_B_kg_s'),
        ('drifted_mass_flow_B', 'mass_flow_B_kg_s'),
        ('duplicate_batch_input', 'duplicate'),
        ('corrupt_results_h5', 'results\\.h5|result header'),
    ):
        monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _make_tampered_batch(mode))
        with pytest.raises(pfc.FineCheckEvidenceError, match=pattern):
            pfc.verify_parametric_design(study_dir, 0, workers=1)
        _assert_untouched()

    # Positive with valid results.h5 header -> commits cleanly; then tampering committed results.h5 or case.yaml breaks audit, load, and export!
    def _ok_with_result_h5(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        res = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )
        cid, cfg, ma, mb = conditions[0]
        case = _prepare_cached_case(cfg, float(ma), float(mb), f'batch:{cid}')
        _write_valid_test_result_h5(case, out_p / 'condition_001' / 'run' / 'results.h5', 'res-1')
        bp = out_p / 'batch.json'
        doc = json.loads(bp.read_text(encoding='utf-8'))
        doc['conditions'][0]['result_file'] = 'condition_001/run/results.h5'
        bp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        return res

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _ok_with_result_h5)
    rep = pfc.verify_parametric_design(study_dir, 0, workers=1)
    fc_rec = json.loads((study_dir / rep['fine_checks']['0']['record_file']).read_text(encoding='utf-8'))
    assert fc_rec['point_verification_status'] == 'passed_formal'
    loaded = job_mod.load_design(study_dir, 0, _air_3d_config().to_dict(), condition_id='C1', grid='fine')
    assert loaded['config']['geometry']['L_cell_mm'] == pytest.approx(7.0, rel=0.0, abs=1e-12)
    assert export_pareto_data(rep, tmp_path / 'h2a_ok.csv', study_dir=study_dir)['n_recommended'] == 1

    # Corrupt committed results.h5 -> audit, read_record, export, and load_design MUST all reject!
    fine_dir = study_dir / fc_rec['directory']
    res_h5 = fine_dir / 'condition_001' / 'run' / 'results.h5'
    orig_h5 = res_h5.read_bytes()
    res_h5.write_bytes(b'corrupted-after-commit')
    with pytest.raises(pfc.FineCheckEvidenceError, match='results\\.h5|result header'):
        pfc.audit_fine_check_evidence(study_dir, rep, strict=True)
    with pytest.raises(pfc.FineCheckEvidenceError):
        read_record(study_dir / 'optimization.json')
    with pytest.raises(pfc.FineCheckEvidenceError):
        export_pareto_data(rep, tmp_path / 'h2a_bad.csv', study_dir=study_dir)
    with pytest.raises(pfc.FineCheckEvidenceError):
        job_mod.load_design(study_dir, 0, _air_3d_config().to_dict(), condition_id='C1', grid='fine')
    res_h5.write_bytes(orig_h5)

    # Swap committed fine case.yaml with L_cell_mm=6.5 -> load_design MUST reject!
    fine_input = json.loads((fine_dir / 'batch-input.json').read_text(encoding='utf-8'))[0]
    fine_cfg = ComputeConfig.from_dict(fine_input['config'])
    bad_case = _prepare_cached_case(
        replace(fine_cfg, geometry=replace(fine_cfg.geometry, L_cell_mm=6.5)),
        float(fine_input['mass_flow_A_kg_s']),
        float(fine_input['mass_flow_B_kg_s']),
        'batch:C1',
    )
    save_case(bad_case, fine_dir / 'condition_001' / 'case.yaml')
    with pytest.raises(pfc.FineCheckEvidenceError, match='saved case configuration|config_snapshot'):
        job_mod.load_design(study_dir, 0, _air_3d_config().to_dict(), condition_id='C1', grid='fine')


def test_r3_h2b_conflicting_acceptance_qualification_policy_and_range_bounds(tmp_path, monkeypatch):
    """H2-B (r3): Reject conflicting acceptance flags, missing qualification sections, policy breaches, and high-Re range bounds."""
    study_dir = tmp_path / 'r3_h2b_study'
    coarse_specs = {
        0: {'Q_cold': 62000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
        1: {'Q_cold': 65000.0, 'dP_A': 14000.0, 'formal': False, 'exploration': True, 'low_re_share': {'A': 0.0, 'B': 0.12}},
    }
    _build_synthetic_study(
        study_dir,
        n_designs=2,
        coarse_specs=coarse_specs,
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
        allow_calibration_transfer=False,
        monkeypatch=monkeypatch,
    )
    before_bytes = (study_dir / 'optimization.json').read_bytes()

    def _assert_untouched():
        assert (study_dir / 'optimization.json').read_bytes() == before_bytes
        reopened = read_record(study_dir / 'optimization.json')
        assert reopened['body']['recommendation_revision'] == 0
        assert reopened['body']['fine_check_summary']['on_demand_checks_attempted'] == 0

    def _run_tamper(design_idx: int, mutate_fn):
        def _batch(conditions, *, output_dir, **kwargs):
            out_p = Path(output_dir)
            is_fine = not out_p.name.startswith('.staging_coarse_')
            sp = coarse_specs[design_idx]
            res = _write_fake_batch(
                out_p, conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
                formal=sp['formal'],
                exploration=sp['exploration'],
                low_re_share=sp.get('low_re_share'),
                policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
            )
            if is_fine:
                bp = out_p / 'batch.json'
                doc = json.loads(bp.read_text(encoding='utf-8'))
                mutate_fn(doc['conditions'][0])
                bp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
            return res

        monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _batch)
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.verify_parametric_design(study_dir, design_idx, workers=1)
        _assert_untouched()

    # 1. Formal batch with nu_re_extrapolated=True
    _run_tamper(0, lambda row: row['acceptance'].__setitem__('nu_re_extrapolated', True))
    # 2. applicability.passed=False while design.requirements.applicability=True
    _run_tamper(0, lambda row: row['qualification']['applicability'].__setitem__('passed', False))
    # 3. Missing required qualification.execution section
    _run_tamper(0, lambda row: row['qualification'].pop('execution'))
    # 4. metrics.passed=False while design.eligible=True
    _run_tamper(0, lambda row: row['qualification']['metrics'].__setitem__('passed', False))
    # 5. Formal claims.ranges observed_max > allowed_max with extrapolated=False
    _run_tamper(0, lambda row: row['claims']['ranges'].append({
        'group': 'final', 'side': 'A', 'source': ['nu', 'air', 'Gyroid'],
        'quantity': 'Re', 'status': 'within_limit', 'extrapolated': False,
        'observed_min': 500.0, 'observed_max': 50000.0,
        'allowed_min': 360.0, 'allowed_max': 17600.0,
    }))
    # 6. Exploration low-Re claims.ranges observed_max > allowed_max
    _run_tamper(1, lambda row: row['claims']['ranges'][0].__setitem__('observed_max', 57000.0))
    # 7. Exploration low_re_corners.sides['B']['re_max'] > allowed_max
    _run_tamper(1, lambda row: row['acceptance']['low_re_corners']['sides']['B'].__setitem__('re_max', 57000.0))
    # 8. calibration_transfer admitted when study policy forbids allow_calibration_transfer
    _run_tamper(1, lambda row: row['acceptance'].__setitem__(
        'calibration_transfer', {'passed': True, 'admitted_flags': ['A:size_transfer'], 'exceptions': ['size_transfer']},
    ))

    # 9. low_re_corners admitted when study policy has allow_low_re_corners=False
    study_no_lowre = tmp_path / 'r3_h2b_no_lowre'
    _build_synthetic_study(
        study_no_lowre,
        n_designs=1,
        coarse_specs={0: {'Q_cold': 62000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False}},
        allow_low_re_corners=False,
        monkeypatch=monkeypatch,
    )
    before_no_lowre = (study_no_lowre / 'optimization.json').read_bytes()

    def _batch_forged_lowre(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_fine = not out_p.name.startswith('.staging_coarse_')
        res = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )
        if is_fine:
            bp = out_p / 'batch.json'
            doc = json.loads(bp.read_text(encoding='utf-8'))
            row = doc['conditions'][0]
            row['qualification']['design']['eligible'] = False
            row['qualification']['design']['status'] = 'rejected'
            row['qualification']['optimization']['passed'] = False
            row['qualification']['optimization']['status'] = 'failed'
            row['qualification']['applicability']['passed'] = False
            row['qualification']['design']['requirements']['applicability'] = False
            row['acceptance']['strict_passed'] = False
            row['acceptance']['low_re_corners'] = {
                'passed': True,
                'max_heat_share': 0.05,
                'sides': {'B': {'heat_share': 0.02}},
                'outside_checks': [],
                'reasons': [],
            }
            bp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        return res

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _batch_forged_lowre)
    with pytest.raises(pfc.FineCheckEvidenceError, match='allow_low_re_corners'):
        pfc.verify_parametric_design(study_no_lowre, 0, workers=1)
    assert (study_no_lowre / 'optimization.json').read_bytes() == before_no_lowre
    assert read_record(study_no_lowre / 'optimization.json')['body']['recommendation_revision'] == 0


def test_r3_h3_candidate_pool_exhausted_prescreen_evidence_sobol_and_bo(tmp_path, monkeypatch):
    """H3 (r3): Legal candidate_pool_exhausted requires matching prescreen evidence for Sobol and BO; forged truncation is rejected."""
    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}

    from tm1.applications.optimization.parametric_space import ParametricSpace

    real_screen_stats = ParametricSpace.screen_candidates_with_stats

    def _run_exhausted_study(method: str, out_dir: Path) -> dict:
        eval_count = {'n': 0}

        def _fake_batch(conditions, *, output_dir, **kwargs):
            idx = int(Path(output_dir).name.removeprefix('design_'))
            eval_count['n'] += 1
            return _write_fake_batch(
                Path(output_dir), conditions,
                metrics_fn=lambda cid, c, ma, mb: {
                    'Q_hot': 60000.0 + idx * 1500.0,
                    'Q_cold': 60000.0 + idx * 1500.0,
                    'dP_A': 12000.0 + idx * 1000.0,
                    'dP_B': 8000.0,
                },
                formal=True,
                policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
            )

        def _exhaust_on_iter2(self_space, candidates, **kwargs):
            if eval_count['n'] >= 3:
                n = len(candidates)
                return np.zeros(n, dtype=bool), {
                    'rejection_counts': {
                        'bounds_cell_grid_mass_vol': n,
                        'speed': 0,
                        'l1c_inlet_re': 0,
                        'l1a_air_df': 0,
                        'l1b_rounded': 0,
                    },
                    'stage_codes': np.ones(n, dtype=np.int8),
                    'scalar_fallback_count': 0,
                    'n_total': n,
                }
            return real_screen_stats(self_space, candidates, **kwargs)

        monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _fake_batch)
        monkeypatch.setattr(ParametricSpace, 'screen_candidates_with_stats', _exhaust_on_iter2)
        return opt.run_parametric_optimization(
            conds,
            output_dir=out_dir,
            variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            port_template='full_open',
            arrangement='cross',
            method=method,
            n_init=2,
            n_iter=2,
            q_batch=1,
            seed=11,
            workers=1,
        )

    # 1. Real Sobol candidate_pool_exhausted passes strict audit, read_record, and export!
    sobol_dir = tmp_path / 'r3_h3_sobol_exhausted'
    sobol_rep = _run_exhausted_study('sobol', sobol_dir)
    assert sobol_rep['status'] == 'completed'
    assert sobol_rep['stop_reason'] == 'candidate_pool_exhausted'
    assert sobol_rep['iteration'] == 2
    assert len(sobol_rep['proposals']) == 1
    assert len(sobol_rep['history']) == 3
    pfc.audit_fine_check_evidence(sobol_dir, sobol_rep, strict=True)
    assert read_record(sobol_dir / 'optimization.json')['body']['stop_reason'] == 'candidate_pool_exhausted'
    assert export_pareto_data(sobol_rep, tmp_path / 'sobol_exhausted.csv', study_dir=sobol_dir)['n_usable'] == 3

    # 2. Forged truncation: delete failed prescreen entry or forge pool_feasible >= q_batch -> REJECTED!
    forged_no_fail = deepcopy(sobol_rep)
    forged_no_fail['analytic_prescreen']['iterations'] = forged_no_fail['analytic_prescreen']['iterations'][:-1]
    with pytest.raises(pfc.FineCheckEvidenceError, match='legal early stop|prescreen'):
        pfc.audit_fine_check_evidence(sobol_dir, forged_no_fail, strict=True)

    forged_still_feasible = deepcopy(sobol_rep)
    forged_still_feasible['analytic_prescreen']['iterations'][-1]['pool_feasible'] = 5
    with pytest.raises(pfc.FineCheckEvidenceError, match='legal early stop|pool_feasible'):
        pfc.audit_fine_check_evidence(sobol_dir, forged_still_feasible, strict=True)

    forged_bad_iter = deepcopy(sobol_rep)
    forged_bad_iter['iteration'] = 1
    with pytest.raises(pfc.FineCheckEvidenceError, match='legal early stop|iteration'):
        pfc.audit_fine_check_evidence(sobol_dir, forged_bad_iter, strict=True)

    # Writing forged truncation to disk blocks fine check (no publish, no budget use) and export!
    bad_dir = tmp_path / 'r3_h3_forged_dir'
    import shutil
    shutil.copytree(sobol_dir, bad_dir)
    (bad_dir / 'optimization.json').write_text(json.dumps(forged_still_feasible, indent=2) + '\n', encoding='utf-8')
    bad_before = (bad_dir / 'optimization.json').read_bytes()
    with pytest.raises(pfc.FineCheckEvidenceError):
        pfc.verify_parametric_design(bad_dir, 0, workers=1)
    assert (bad_dir / 'optimization.json').read_bytes() == bad_before
    with pytest.raises(pfc.FineCheckEvidenceError):
        export_pareto_data(forged_still_feasible, tmp_path / 'forged.csv', study_dir=bad_dir)
    # Original clean study remains reopenable.
    assert read_record(sobol_dir / 'optimization.json')['body']['stop_reason'] == 'candidate_pool_exhausted'

    # 3. Real BO (qlognehvi) candidate_pool_exhausted when BoTorch is available (runs in BO env).
    try:
        opt._bo_versions()
        has_bo = True
    except Exception:
        has_bo = False
    if has_bo:
        bo_dir = tmp_path / 'r3_h3_bo_exhausted'
        bo_rep = _run_exhausted_study('qlognehvi', bo_dir)
        assert bo_rep['status'] == 'completed'
        assert bo_rep['stop_reason'] == 'candidate_pool_exhausted'
        assert bo_rep['iteration'] == 2
        assert len(bo_rep['proposals']) == 1
        pfc.audit_fine_check_evidence(bo_dir, bo_rep, strict=True)
        assert export_pareto_data(bo_rep, tmp_path / 'bo_exhausted.csv', study_dir=bo_dir)['n_usable'] == 3


def test_r3_h3_export_rejects_stale_report_missing_disk_and_same_rev_drift(tmp_path, monkeypatch):
    """H3-export (r3): Parametric export reads current on-disk report, rejects stale/mismatched report objects and corrupt disk; D1 unchanged."""
    study_dir = tmp_path / 'r3_h3_export_study'
    coarse_specs = {
        0: {'Q_cold': 62000.0, 'dP_A': 14000.0, 'formal': True, 'exploration': False},
        1: {'Q_cold': 70000.0, 'dP_A': 11000.0, 'formal': True, 'exploration': False},
    }
    _build_synthetic_study(study_dir, n_designs=2, coarse_specs=coarse_specs, monkeypatch=monkeypatch)

    def ok_batch(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        idx = int(out_p.name.split('_')[2])
        sp = coarse_specs[idx]
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_batch)
    rep1 = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep1['recommendation_revision'] == 1
    assert rep1['recommended_indices'] == [0]

    rep2 = pfc.verify_parametric_design(study_dir, 1, workers=1)
    assert rep2['recommendation_revision'] == 2
    assert rep2['recommended_indices'] == [1]

    # Exporting stale rev-1 report against rev-2 disk MUST fail for BOTH CSV and XLSX!
    with pytest.raises(pfc.FineCheckEvidenceError, match='stale|revision|disk'):
        export_pareto_data(rep1, tmp_path / 'stale.csv', study_dir=study_dir)
    with pytest.raises(pfc.FineCheckEvidenceError, match='stale|revision|disk'):
        export_pareto_data(rep1, tmp_path / 'stale.xlsx', study_dir=study_dir)

    # Same-revision in-memory content drift MUST fail!
    drifted = deepcopy(rep2)
    drifted['recommended_indices'] = [0]
    with pytest.raises(pfc.FineCheckEvidenceError, match='disagrees with current on-disk'):
        export_pareto_data(drifted, tmp_path / 'drifted.csv', study_dir=study_dir)

    # Current rev-2 report succeeds for both CSV and XLSX!
    assert export_pareto_data(rep2, tmp_path / 'cur.csv', study_dir=study_dir)['n_pareto'] == 1
    assert export_pareto_data(rep2, tmp_path / 'cur.xlsx', study_dir=study_dir)['n_pareto'] == 1

    # Corrupt/empty on-disk optimization.json MUST fail export even with valid in-memory rep2!
    opt_p = study_dir / 'optimization.json'
    orig_opt = opt_p.read_bytes()
    opt_p.write_text('{corrupt', encoding='utf-8')
    with pytest.raises(pfc.FineCheckEvidenceError, match='corrupt on-disk|optimization.json'):
        export_pareto_data(rep2, tmp_path / 'corrupt_disk.csv', study_dir=study_dir)
    opt_p.write_bytes(orig_opt)
    assert read_record(opt_p)['body']['recommendation_revision'] == 2

    # Legacy D1 (optimization_v1) export stays completely unchanged without study_dir!
    d1_report = {
        'format': 'optimization_v1',
        'status': 'completed',
        'pareto_indices': [0],
        'history': [
            {
                'index': 0,
                'directory': 'design_0000',
                'status': 'completed',
                'objectives': {'pressure_ratio': 0.91, 'heat_gain_percent': 7.5},
            },
        ],
    }
    assert export_pareto_data(d1_report, tmp_path / 'd1_r3.csv') == {'n_usable': 1, 'n_pareto': 1}


def test_r3_m1_exact_ranking_rejects_1ulp_tamper(tmp_path, monkeypatch):
    """Medium 1 (r3): 1-ULP tamper on fine_checks objectives in optimization.json is rejected by audit, read_record, and export."""
    study_dir = tmp_path / 'r3_m1_study'
    coarse_specs = {
        0: {'Q_cold': 64000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
        1: {'Q_cold': 64000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
    }
    _build_synthetic_study(study_dir, n_designs=2, coarse_specs=coarse_specs, monkeypatch=monkeypatch)

    def ok_batch(conditions, *, output_dir, **kwargs):
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_batch)
    pfc.verify_parametric_design(study_dir, 0, workers=1)
    rep = pfc.verify_parametric_design(study_dir, 1, workers=1)

    opt_p = study_dir / 'optimization.json'
    orig_bytes = opt_p.read_bytes()
    tampered = deepcopy(rep)
    assert tampered['recommended_indices'] == [0, 1]
    u0 = float(tampered['fine_checks']['0']['fine_objectives']['U'])
    tampered['fine_checks']['0']['fine_objectives']['U'] = float(np.nextafter(u0, np.inf))
    pfc.apply_parametric_recommendations(tampered)
    assert tampered['recommended_indices'] == [0]
    opt_p.write_text(json.dumps(tampered, indent=2) + '\n', encoding='utf-8')

    with pytest.raises(pfc.FineCheckEvidenceError, match='fine_objectives'):
        pfc.audit_fine_check_evidence(study_dir, tampered, strict=True)
    with pytest.raises(pfc.FineCheckEvidenceError):
        read_record(opt_p)
    with pytest.raises(pfc.FineCheckEvidenceError):
        export_pareto_data(tampered, tmp_path / 'm1_tamper.csv', study_dir=study_dir)

    opt_p.write_bytes(orig_bytes)
    assert read_record(opt_p)['body']['recommendation_revision'] == 2


def test_r3_m2_fatal_error_during_resume_reopens_cleanly_without_recommendations(tmp_path, monkeypatch):
    """Medium 2 (r3): Fatal error on an earlier row during resume clears stale fine_checks so diagnostic report reopens cleanly with no recommendations."""
    from tm1.applications.optimization.multi_condition import PausedRun

    study_dir = tmp_path / 'r3_m2_src'
    resume_dir = tmp_path / 'r3_m2_resume'
    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}
    coarse_specs = {
        0: {'Q_cold': 62000.0, 'dP_A': 12000.0},
        1: {'Q_cold': 68000.0, 'dP_A': 16000.0},
    }

    def coarse_eval(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        sp = coarse_specs[idx]
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    pause_flag = {'paused': False}
    fine_count = {'n': 0}

    def fine_eval(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = out_p.name.startswith('.staging_coarse_')
        idx = int(out_p.name.split('_')[2])
        sp = coarse_specs[idx]
        res = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )
        if not is_rc:
            fine_count['n'] += 1
        elif fine_count['n'] == 1:
            pause_flag['paused'] = True
        return res

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', coarse_eval)
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', fine_eval)

    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=study_dir,
            variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            port_template='full_open',
            arrangement='cross',
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=7,
            fine_check={'enabled': True, 'k_fine': 2, 'max_extra_after_flips': 0},
            pause_check=lambda: pause_flag['paused'],
            workers=1,
        )

    # During resume, design_0000 encounters an OSError while design_0001 is still completed.
    def fatal_on_first(conditions, *, output_dir, **kwargs):
        if Path(output_dir).name == 'design_0000':
            raise OSError('simulated fatal error on design_0000 during resume')
        return coarse_eval(conditions, output_dir=output_dir, **kwargs)

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', fatal_on_first)
    with pytest.raises(OSError, match='simulated fatal error on design_0000'):
        opt.resume_parametric_optimization(study_dir / 'optimization.json', output_dir=resume_dir, workers=1)

    reopened = read_record(resume_dir / 'optimization.json')
    body = reopened['body']
    assert body['status'] == 'failed'
    assert body['stop_reason'] == 'fatal_error'
    assert body['history'][0]['status'] == 'error'
    assert body['history'][1]['status'] == 'completed'
    assert body['fine_checks'] == {}
    assert body['recommendation_revision'] == 0
    assert body['recommended_indices'] == []
    assert body['verified_pareto_indices'] == []


def test_r3_m3_pause_inside_builtin_batch_points_to_optimization_json_and_resumes(tmp_path, monkeypatch):
    """Medium 3 (r3): PausedRun raised inside a built-in fine batch cleans staging, points checkpoint to optimization.json, and resumes cleanly."""
    from tm1.applications.optimization.multi_condition import PausedRun

    study_dir = tmp_path / 'r3_m3_pause_in_batch'
    resume_dir = tmp_path / 'r3_m3_resume_in_batch'
    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}
    coarse_specs = {
        0: {'Q_cold': 62000.0, 'dP_A': 12000.0},
        1: {'Q_cold': 68000.0, 'dP_A': 16000.0},
    }

    def coarse_eval(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        sp = coarse_specs[idx]
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    paused_once = {'done': False}

    def fine_eval_pause_in_batch(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = out_p.name.startswith('.staging_coarse_')
        idx = int(out_p.name.split('_')[2])
        sp = coarse_specs[idx]
        if not is_rc and not paused_once['done']:
            paused_once['done'] = True
            raise PausedRun(out_p / 'batch.json')
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', coarse_eval)
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', fine_eval_pause_in_batch)

    with pytest.raises(PausedRun) as exc_info:
        opt.run_parametric_optimization(
            conds,
            output_dir=study_dir,
            variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            port_template='full_open',
            arrangement='cross',
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=7,
            fine_check={'enabled': True, 'k_fine': 2, 'max_extra_after_flips': 0},
            workers=1,
        )

    ckpt = Path(exc_info.value.checkpoint_file)
    assert ckpt == study_dir / 'optimization.json'
    assert ckpt.is_file()
    paused_doc = json.loads(ckpt.read_text(encoding='utf-8'))
    assert paused_doc['status'] == 'paused'
    assert paused_doc['stage'] == 'fine_check'
    assert 'optimization.json' in str(paused_doc['reason'])
    assert '.staging_' not in str(paused_doc['reason'])
    # Staging directory was cleaned up.
    assert not any(p.name.startswith('.staging_') for p in (study_dir / 'fine_checks').iterdir())

    # Resume directly from exc.checkpoint_file completes cleanly!
    resumed = opt.resume_parametric_optimization(ckpt, output_dir=resume_dir, workers=1)
    assert resumed['status'] == 'completed'
    assert resumed['fine_check_summary']['auto_checks_attempted'] == 2
    pfc.audit_fine_check_evidence(resume_dir, resumed, strict=True)


def test_r3_m4_independent_half_up_edge_tie_and_paired_narrow_box():
    """M4 (r3): Independent edge half-up runs first (9.2, 30.5 -> 9, 31); out-of-box falls back to nearest in-box integer edge pair."""
    # Single port: raw edges [9.2, 30.5] -> independent half-up gives [9, 31] (NOT [9, 30]!).
    e_lo, e_hi, _, _, ok = pfc._round_single_port_edges_mm(
        0.1985, 0.213, 0.100, ctr_bounds=(0.12, 0.45), w_bounds=(0.15, 0.35),
    )
    assert ok and (e_lo, e_hi) == (9, 31)
    assert (e_hi - e_lo) == 22
    assert (e_lo + e_hi) / 2.0 == pytest.approx(20.0, rel=0.0, abs=1e-15)

    # Paired ports: raw edges [9.2, 30.5] and [59.2, 80.5] -> independent half-up gives [9, 31] and [59, 81].
    p_res = pfc._round_paired_ports_edges_mm(
        0.1985, 0.6985, 0.213, 0.100,
        in_ctr_bounds=(0.12, 0.45), out_ctr_bounds=(0.55, 0.88), w_bounds=(0.15, 0.35),
    )
    assert p_res[-1] is True
    assert p_res[:4] == (9, 31, 59, 81)

    # Independent half-up width 22 mm exceeds w_bounds=(0.15, 0.215) -> falls back to nearest in-box pair [9, 30] (w=21 mm).
    e_lo2, e_hi2, _, _, ok2 = pfc._round_single_port_edges_mm(
        0.1985, 0.213, 0.100, ctr_bounds=(0.12, 0.45), w_bounds=(0.15, 0.215),
    )
    assert ok2 and (e_lo2, e_hi2) == (9, 30) and (e_hi2 - e_lo2) == 21


def test_r3_low_fine_check_summary_tamper_and_worker_budget_conflict_code(tmp_path, monkeypatch):
    """Low (r3): Tampered fine_check_summary enabled/budget fields fail audit; worker budget shrink returns job.state_conflict."""
    study_dir = tmp_path / 'r3_low_study'
    coarse_specs = {
        0: {'Q_cold': 62000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
        1: {'Q_cold': 68000.0, 'dP_A': 16000.0, 'formal': True, 'exploration': False},
    }
    _build_synthetic_study(study_dir, n_designs=2, coarse_specs=coarse_specs, monkeypatch=monkeypatch)

    def ok_batch(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        idx = int(out_p.name.split('_')[2])
        sp = coarse_specs[idx]
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_batch)
    rep = pfc.run_automatic_fine_checks(
        study_dir, fine_check={'enabled': True, 'k_fine': 2, 'max_extra_after_flips': 0}, workers=1,
    )

    # 1. Tampering enabled, auto_budget_target, or auto_budget_max in fine_check_summary MUST fail audit and read_record!
    opt_p = study_dir / 'optimization.json'
    orig_bytes = opt_p.read_bytes()
    for key, bad_val in (('enabled', False), ('auto_budget_target', 777), ('auto_budget_max', 0)):
        tampered = deepcopy(rep)
        tampered['fine_check_summary'][key] = bad_val
        opt_p.write_text(json.dumps(tampered, indent=2) + '\n', encoding='utf-8')
        with pytest.raises(pfc.FineCheckEvidenceError, match=key):
            pfc.audit_fine_check_evidence(study_dir, tampered, strict=True)
        with pytest.raises(pfc.FineCheckEvidenceError):
            read_record(opt_p)
    opt_p.write_bytes(orig_bytes)

    # 2. Worker fine_check route maps budget shrink to job.state_conflict (NOT internal.error) and keeps old report intact!
    class _Ctx:
        cli = False
        job_directory = None
        control = RunControl()
        cpu_threads = 1
        cause = None

        def emit(self, kind, data):
            pass

    outcome = job_mod.fine_check(
        {
            'study_dir': str(study_dir),
            'mode': 'auto',
            'k_fine': 1,
            'max_extra_after_flips': 0,
            'workers': 1,
        },
        _Ctx(),
    )
    assert outcome['state'] == 'failed'
    assert outcome['error']['code'] == 'job.state_conflict'
    assert (study_dir / 'optimization.json').read_bytes() == orig_bytes
    assert read_record(opt_p)['body']['fine_check_config']['k_fine'] == 2


# ---------------------------------------------------------------------------
# 8. Astra r4 regression tests (H1, H3, H6 — every test fails on a098d15d)
# ---------------------------------------------------------------------------


def _build_prod_applicability_evidence(
    re_a0: float,
    re_b0: float,
    *,
    fluid_a: str = 'air',
    fluid_b: str = 'water',
    re_a_rest: float | None = None,
    re_b_rest: float | None = None,
    inlet_re_a: float | None = None,
    inlet_re_b: float | None = None,
    corner_limit: float = 1.0,
) -> tuple[dict, dict, dict, dict, bool]:
    """Generate unmodified production qualification, claims, and acceptance via multi_condition helpers."""
    import math
    from tm1.applications.optimization import multi_condition as mc
    from tm1.data_types.portable_data import mutable_data
    from tm1.model_configs.model_parameters import load_model_parameters
    from tm1.physical_models.fluid_props import get
    from tm1.physical_models.tpms_calc import nu_re_window
    from tm1.postprocess.api import evaluate_qualification
    from tests.python.optimization_tm1.test_multi_condition import _row

    props = {
        'air': {'rho': 1.1, 'mu': 2.0e-5, 'k': 0.03, 'cp': 1010.0},
        'water': {'rho': 996.0, 'mu': 8.5e-4, 'k': 0.61, 'cp': 4180.0},
    }
    d_h = 0.004
    a_0 = 800.0
    l_cell = 0.007
    laminar_floor = load_model_parameters()['nu']['laminar_floor']
    cid, field, perf = _row('C1')
    shape = (2, 2, 2)
    if re_a_rest is None:
        re_a_rest = 800.0 if fluid_a == 'air' else 110.0
    if re_b_rest is None:
        re_b_rest = 110.0 if fluid_b == 'water' else 800.0
    re_map = {'A': np.full(shape, re_a_rest, dtype=np.float64), 'B': np.full(shape, re_b_rest, dtype=np.float64)}
    re_map['A'][0, 0, 0] = re_a0
    re_map['B'][0, 0, 0] = re_b0
    fluids = {'A': fluid_a, 'B': fluid_b}

    fields = mutable_data(field.fields)
    fields['Ts'] = np.full(shape, 335.0, dtype=np.float64)
    for side in ('A', 'B'):
        fl = fluids[side]
        p = props[fl]
        re_arr = re_map[side]
        u_arr = re_arr * p['mu'] / (p['rho'] * d_h) - 1e-12
        target_re0 = float(re_arr[0, 0, 0])
        u0 = float(u_arr[0, 0, 0])
        candidates = [
            u0,
            math.nextafter(u0, math.inf),
            math.nextafter(u0, -math.inf),
            math.nextafter(math.nextafter(u0, math.inf), math.inf),
            math.nextafter(math.nextafter(u0, -math.inf), -math.inf),
        ]
        u_arr[0, 0, 0] = min(
            candidates,
            key=lambda uv: abs(p['rho'] * (abs(uv) + 1e-12) * d_h / p['mu'] - target_re0),
        )
        fields['uc' + side] = u_arr
        fields['vc' + side] = np.zeros(shape, dtype=np.float64)
        fields['wc' + side] = np.zeros(shape, dtype=np.float64)
        nu_arr = get(fl).nu('Gyroid', np.maximum(re_arr, 1.0), None, l_cell * 1000.0, d_h * 1000.0, p['cp'] * p['mu'] / p['k'])
        fields['h_v' + side] = a_0 * np.maximum(nu_arr, laminar_floor) * p['k'] / d_h
        t_arr = np.full(shape, 320.0 if fl == 'water' else 350.0, dtype=np.float64)
        if fl == 'water':
            t_arr[0, 0, 0] = 285.0
        fields['T' + side.lower()] = t_arr

    inlet_rows = []
    final_rows = []
    for side in ('A', 'B'):
        fl = fluids[side]
        lo, hi = nu_re_window(fl)
        inlet_override = inlet_re_a if side == 'A' else inlet_re_b
        re_in = inlet_override if inlet_override is not None else (1000.0 if fl == 'air' else 500.0)
        inlet_rows.append({
            'captured': True, 'side': side, 'stage': 'inlet', 'layout': 'scalar',
            'source': ['nu', fl, 'Gyroid'],
            'quantity': 'Re', 'unit': '-', 'shape': [1], 'bounds': [lo, hi],
            'minimum': [re_in, [0]], 'maximum': [re_in, [0]],
            'low': int(re_in < lo), 'high': int(re_in > hi), 'size': 1, 'nonfinite': 0,
        })
        re_arr = re_map[side]
        re_clamped = np.maximum(re_arr, 1.0)
        for tag, arr in (('nu_raw', re_arr), ('nu', re_clamped)):
            min_idx = list(np.unravel_index(int(np.argmin(arr)), shape))
            max_idx = list(np.unravel_index(int(np.argmax(arr)), shape))
            final_rows.append({
                'captured': True, 'side': side, 'stage': 'main', 'layout': 'cell',
                'source': [tag, fl, 'Gyroid'],
                'quantity': 'Re', 'unit': '-', 'shape': list(shape), 'bounds': [lo, hi],
                'minimum': [float(arr.min()), min_idx], 'maximum': [float(arr.max()), max_idx],
                'low': int(np.count_nonzero(arr < lo)), 'high': int(np.count_nonzero(arr > hi)),
                'size': int(arr.size), 'nonfinite': 0,
            })

    meta = mutable_data(field.metadata)
    meta['execution_record']['sides'] = {side: {'fluid': fluids[side], 'solved': True} for side in ('A', 'B')}
    meta['applicability_evidence'] = {
        'version': 'applicability_evidence_v1',
        'inlet_recorded': True,
        'inlet': inlet_rows,
        'final': final_rows,
        'scope_notes': ['range membership is not experimental validation'],
        'required': [{'group': 'final', 'side': side, 'source': ['nu_raw', fluids[side], 'Gyroid']} for side in ('A', 'B')],
    }
    meta['parameters'] = {
        **meta.get('parameters', {}),
        'fluid_type_A': fluid_a,
        'fluid_type_B': fluid_b,
        'tpms_type': 'Gyroid',
        'delta_levelset': 0.0,
        'continuous_field': False,
        'df_mode': 'cfd_smooth',
        'thermal_geometry': {'uniform': {'D_h': d_h, 'A_0': a_0}},
        'prepared': {'properties': {side: dict(props[fluids[side]]) for side in ('A', 'B')}},
    }
    meta['design_fields'] = {'L_field_m': np.array(l_cell)}
    field = replace(field, fields=fields, metadata=meta)
    qual = evaluate_qualification(field, perf.metrics)
    perf = replace(perf, qualification=qual)

    accs: dict = {}
    quals: dict = {}
    admitted = True
    try:
        mc._condition_metrics(
            [(cid, field, perf)],
            (cid,),
            'candidate',
            acceptances=accs,
            qualifications=quals,
            corner_limit=corner_limit,
            include_low_re_margin=True,
        )
    except ValueError:
        admitted = False
    ev = mc._field_evidence_before_release(
        field,
        quals[cid],
        accs[cid],
        low_re_eligibility_cap=corner_limit,
        include_low_re_margin=True,
    )
    cond_row = {
        'condition_id': cid,
        'status': 'completed' if admitted else 'failed',
        'stage': 'qualification',
        'failure_kind': None if admitted else 'applicability',
        'qualification': quals[cid],
        'acceptance': accs[cid],
        'claims': ev['claims'],
        'df_application': ev['df_application'],
        'df_metadata': ev['df_metadata'],
        'df_mode': 'cfd_smooth',
        'eligibility': ev['eligibility'],
        'drag_sources': ev['drag_sources'],
    }
    return cond_row, quals[cid], ev['claims'], accs[cid], admitted


def test_r4_h1_production_evidence_low_re_exploration_and_normal_rejects(tmp_path, monkeypatch):
    """H1 (r4): Unmodified production evidence classifies within-margin low-Re as exploration and normal rejects as reject/flip, never evidence errors."""
    policy = {
        'allow_nu_re_extrapolation': False,
        'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0,
        'allow_df_speed_admission': False,
        'allow_calibration_transfer': False,
    }

    for fluid_a, fluid_b in (('air', 'water'), ('water', 'air')):
        cfg_snap = {'geometry': {'tpms': 'Gyroid'}, 'fluid_A': {'type': fluid_a}, 'fluid_B': {'type': fluid_b}}

        def _pair(air_val: float, water_val: float) -> tuple[float, float]:
            return (air_val, water_val) if fluid_a == 'air' else (water_val, air_val)

        # 1. Legal within-margin low-Re (water 85 in [81, 90], air 500): strict_passed=True, exploration only!
        row_margin, _, claims_m, acc_m, admitted_m = _build_prod_applicability_evidence(
            *_pair(500.0, 85.0), fluid_a=fluid_a, fluid_b=fluid_b,
        )
        assert admitted_m is True
        assert acc_m['strict_passed'] is True
        assert acc_m['nu_re_extrapolated'] is True
        assert claims_m['extrapolated'] is True
        elig_m = pfc._recompute_condition_eligibility(row_margin, f'margin_{fluid_a}_{fluid_b}', policy=policy, cfg_snap=cfg_snap)
        assert (elig_m['formal_eligible'], elig_m['exploration_eligible']) == (False, True)

        # 2. Legal outside-limit low-Re (water 70, air 500): exploration only!
        row_low, _, _, _, admitted_l = _build_prod_applicability_evidence(
            *_pair(500.0, 70.0), fluid_a=fluid_a, fluid_b=fluid_b,
        )
        assert admitted_l is True
        elig_l = pfc._recompute_condition_eligibility(row_low, f'low_{fluid_a}_{fluid_b}', policy=policy, cfg_snap=cfg_snap)
        assert (elig_l['formal_eligible'], elig_l['exploration_eligible']) == (False, True)

        # 3. Formal control (water 110, air 800): formal!
        row_formal, _, _, _, admitted_f = _build_prod_applicability_evidence(
            *_pair(800.0, 110.0), fluid_a=fluid_a, fluid_b=fluid_b,
        )
        assert admitted_f is True
        elig_f = pfc._recompute_condition_eligibility(row_formal, f'formal_{fluid_a}_{fluid_b}', policy=policy, cfg_snap=cfg_snap)
        assert (elig_f['formal_eligible'], elig_f['exploration_eligible']) == (True, False)

        # 4. Normal rejects: water 70..57000, mixed same-side 85..52000, air 16500, air inlet 380 -> (False, False), NO evidence error!
        water_rest_kw = 're_b_rest' if fluid_b == 'water' else 're_a_rest'
        air_inlet_kw = 'inlet_re_a' if fluid_a == 'air' else 'inlet_re_b'
        normal_rejects = [
            ('water_70_57000', _pair(500.0, 70.0), {water_rest_kw: 57000.0}, False),
            ('water_85_52000_mixed', _pair(500.0, 85.0), {water_rest_kw: 52000.0}, False),
            ('air_16500', _pair(16500.0, 110.0), {}, True),
            ('air_inlet_380', _pair(500.0, 110.0), {air_inlet_kw: 380.0}, True),
        ]
        for tag, pair_re, kw, exp_admitted in normal_rejects:
            row_rej, _, _, _, admitted_r = _build_prod_applicability_evidence(
                *pair_re, fluid_a=fluid_a, fluid_b=fluid_b, **kw,
            )
            assert admitted_r is exp_admitted
            elig_r = pfc._recompute_condition_eligibility(
                row_rej, f'{tag}_{fluid_a}_{fluid_b}', policy=policy, cfg_snap=cfg_snap,
            )
            assert (elig_r['formal_eligible'], elig_r['exploration_eligible']) == (False, False)
            assert bool(elig_r['unapproved_rejects'])

        # 5. True conflict: forging nu_re_extrapolated=True onto clean formal row STILL raises FineCheckEvidenceError!
        forged_formal = deepcopy(row_formal)
        forged_formal['acceptance']['nu_re_extrapolated'] = True
        with pytest.raises(pfc.FineCheckEvidenceError, match='nu_re_extrapolated'):
            pfc._recompute_condition_eligibility(forged_formal, f'forged_{fluid_a}_{fluid_b}', policy=policy, cfg_snap=cfg_snap)

    # End-to-end: normal mixed-range reject during fine check records a clean flip (NOT FineCheckEvidenceError / fatal_error).
    study_dir = tmp_path / 'r4_h1_flip_study'
    coarse_specs = {
        0: {'Q_cold': 62000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
    }
    _build_synthetic_study(
        study_dir,
        n_designs=1,
        coarse_specs=coarse_specs,
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
        monkeypatch=monkeypatch,
    )
    prod_rej_row, prod_rej_qual, prod_rej_claims, prod_rej_acc, _ = _build_prod_applicability_evidence(
        500.0, 70.0, fluid_a='air', fluid_b='water', re_b_rest=57000.0,
    )

    def _batch_normal_reject_on_fine(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_fine = not out_p.name.startswith('.staging_coarse_')
        res = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )
        if is_fine:
            bp = out_p / 'batch.json'
            doc = json.loads(bp.read_text(encoding='utf-8'))
            row = doc['conditions'][0]
            row['status'] = 'failed'
            row['stage'] = 'qualification'
            row['failure_kind'] = 'applicability'
            row['reason'] = 'ValueError: outside_limit water 70..57000'
            qual_for_batch = deepcopy(prod_rej_qual)
            phases_e = qual_for_batch.get('physical', {}).get('balance', {}).get('energy', {}).get('phases', {})
            if 'A' in phases_e and isinstance(phases_e['A'], dict):
                phases_e['A']['advective_out_sum'] = -62000.0
            if 'B' in phases_e and isinstance(phases_e['B'], dict):
                phases_e['B']['advective_out_sum'] = 62000.0
            row['qualification'] = deepcopy(qual_for_batch)
            row['acceptance'] = deepcopy(prod_rej_acc)
            row['claims'] = deepcopy(prod_rej_claims)
            row['eligibility'] = deepcopy(prod_rej_row['eligibility'])
            doc['status'] = 'failed'
            doc['stage'] = 'qualification'
            doc['reason'] = pfc._NORMAL_PHYSICAL_BATCH_FAILURE_REASON
            bp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
            mp = out_p / 'condition_001' / 'run' / 'metrics.json'
            mdoc = json.loads(mp.read_text(encoding='utf-8'))
            mdoc['source_result_id'] = qual_for_batch['source_result_id']
            mdoc['qualification'] = deepcopy(qual_for_batch)
            mp.write_text(json.dumps(mdoc, indent=2) + '\n', encoding='utf-8')
            res['status'] = 'failed'
        return res

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _batch_normal_reject_on_fine)
    rep_flip = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep_flip['fine_checks']['0']['point_verification_status'] == 'flipped'
    assert read_record(study_dir / 'optimization.json')['body']['recommended_indices'] == []


def test_r4_h3_result_header_grid_identity_and_convergence_binding(tmp_path, monkeypatch):
    """H3 (r4): Declared results.h5 must match real CaseData grid per axis, case_id, and completed/converged status; post-publish tamper fails export."""
    study_dir = tmp_path / 'r4_h3_study'
    coarse_specs = {
        0: {'Q_cold': 62000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
    }
    _build_synthetic_study(study_dir, n_designs=1, coarse_specs=coarse_specs, monkeypatch=monkeypatch)
    before_bytes = (study_dir / 'optimization.json').read_bytes()

    def _assert_untouched():
        assert (study_dir / 'optimization.json').read_bytes() == before_bytes
        reopened = read_record(study_dir / 'optimization.json')
        assert reopened['body']['recommendation_revision'] == 0
        assert reopened['body']['fine_check_summary']['on_demand_checks_attempted'] == 0

    def _write_custom_result_h5(case: CaseData, path: Path, *, result_id: str = 'res-1', case_id: str | None = None, converged: bool = True, execution: str = 'completed') -> None:
        from tm1.data_types.field_result import FieldResult, SCHEMA_VERSION
        from tm1.file_io.result_io import save_result

        nx, ny, nz = len(case.grid['dx']), len(case.grid['dy']), len(case.grid['dz'])
        rs = {'execution': execution, 'converged': converged, 'stage': 'full_solve'}
        if execution == 'rejected':
            rs['reason'] = 'rejected'
            rs['rejection_stage'] = 'post_solve_envelope'
        res = FieldResult(
            result_id=result_id,
            case_id=case.case_id if case_id is None else case_id,
            backend_id='full_3d',
            schema_version=SCHEMA_VERSION,
            backend_version='test',
            grid=dict(case.grid),
            fields={'T_fA': np.full((nx, ny, nz), 350.0, dtype=np.float64)},
            field_metadata={'T_fA': {'unit': 'K', 'axes': ('x', 'y', 'z'), 'location': 'cell', 'state': 'available'}},
            run_status=rs,
            metadata={'design_fields': {}},
            model_refs=(),
        )
        save_result(res, path)

    def _make_h3_batch(mode: str):
        def _batch(conditions, *, output_dir, **kwargs):
            out_p = Path(output_dir)
            is_fine = not out_p.name.startswith('.staging_coarse_')
            res = _write_fake_batch(
                out_p, conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
                formal=True,
                policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
            )
            if not is_fine:
                return res
            cid, cfg, ma, mb = conditions[0]
            fine_case = _prepare_cached_case(cfg, float(ma), float(mb), f'batch:{cid}')
            res_p = out_p / 'condition_001' / 'run' / 'results.h5'
            bp = out_p / 'batch.json'
            doc = json.loads(bp.read_text(encoding='utf-8'))
            doc['conditions'][0]['result_file'] = 'condition_001/run/results.h5'
            if mode == 'coarse_grid_result':
                coarse_cfg = replace(cfg, solver=replace(cfg.solver, Nx=8, Ny=6, Nz=4))
                coarse_case = _prepare_cached_case(coarse_cfg, float(ma), float(mb), f'batch:{cid}')
                _write_custom_result_h5(coarse_case, res_p)
            elif mode == 'unconverged_result':
                _write_custom_result_h5(fine_case, res_p, converged=False)
            elif mode == 'missing_batch_case_id_foreign_result':
                doc['conditions'][0].pop('case_id', None)
                _write_custom_result_h5(fine_case, res_p, case_id='other:C2')
            elif mode == 'valid_fine':
                _write_custom_result_h5(fine_case, res_p)
            bp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
            return res
        return _batch

    for mode, pattern in (
        ('coarse_grid_result', 'grid\\.dx|CaseData grid'),
        ('unconverged_result', 'converged|run_status'),
        ('missing_batch_case_id_foreign_result', 'case_id'),
    ):
        monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _make_h3_batch(mode))
        with pytest.raises(pfc.FineCheckEvidenceError, match=pattern):
            pfc.verify_parametric_design(study_dir, 0, workers=1)
        _assert_untouched()

    # Valid fine results.h5 publishes cleanly, reopens, and exports.
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _make_h3_batch('valid_fine'))
    rep = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep['recommendation_revision'] == 1
    assert rep['recommended_indices'] == [0]
    assert export_pareto_data(rep, tmp_path / 'h3_ok.csv', study_dir=study_dir)['n_recommended'] == 1

    # Post-publish corruption: replacing committed fine results.h5 with converged=False refuses audit, read_record, and export!
    fc_dir = study_dir / rep['fine_checks']['0']['directory']
    fine_in = json.loads((fc_dir / 'batch-input.json').read_text(encoding='utf-8'))[0]
    fine_case = _prepare_cached_case(
        ComputeConfig.from_dict(fine_in['config']),
        float(fine_in['mass_flow_A_kg_s']),
        float(fine_in['mass_flow_B_kg_s']),
        'batch:C1',
    )
    _write_custom_result_h5(fine_case, fc_dir / 'condition_001' / 'run' / 'results.h5', converged=False)
    with pytest.raises(pfc.FineCheckEvidenceError, match='converged|run_status'):
        pfc.audit_fine_check_evidence(study_dir, rep, strict=True)
    with pytest.raises(pfc.FineCheckEvidenceError):
        read_record(study_dir / 'optimization.json')
    with pytest.raises(pfc.FineCheckEvidenceError):
        export_pareto_data(rep, tmp_path / 'h3_bad_after.csv', study_dir=study_dir)


def test_r4_h6_concurrent_auto_commit_with_late_pause_and_cancel_preserves_budget(tmp_path, monkeypatch):
    """H6 (r4): Concurrent auto K=2 commit + late PausedRun or CancelledError from older K=1 task preserves K=2 budget, reopen, resume, and continue."""
    from tm1.applications.optimization.multi_condition import PausedRun
    from tm1.run_control.module_ports import CancelledError

    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}
    coarse_specs = {
        0: {'Q_cold': 62000.0, 'dP_A': 12000.0},
        1: {'Q_cold': 66000.0, 'dP_A': 14000.0},
        2: {'Q_cold': 70000.0, 'dP_A': 18000.0},
    }

    for late_mode in ('pause', 'cancel'):
        study_dir = tmp_path / f'r4_h6_{late_mode}'
        resume_dir = tmp_path / f'r4_h6_{late_mode}_resume'

        def _coarse_eval(conditions, *, output_dir, **kwargs):
            idx = int(Path(output_dir).name.removeprefix('design_'))
            sp = coarse_specs[idx]
            return _write_fake_batch(
                Path(output_dir), conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
                formal=True,
                policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
            )

        state = {'in_nested': False, 'triggered': False}

        def _fine_eval_race(conditions, *, output_dir, **kwargs):
            out_p = Path(output_dir)
            idx = int(out_p.name.split('_')[2])
            sp = coarse_specs[idx]
            if not state['in_nested'] and not state['triggered'] and out_p.name.startswith('.staging_coarse_'):
                state['triggered'] = True
                state['in_nested'] = True
                try:
                    pfc.run_automatic_fine_checks(
                        study_dir,
                        fine_check={'enabled': True, 'k_fine': 2, 'max_extra_after_flips': 0},
                        workers=1,
                    )
                finally:
                    state['in_nested'] = False
                if late_mode == 'pause':
                    raise PausedRun(out_p / 'batch.json')
                raise CancelledError('simulated late cancel after concurrent commit')
            return _write_fake_batch(
                out_p, conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': sp['Q_cold'], 'Q_cold': sp['Q_cold'], 'dP_A': sp['dP_A'], 'dP_B': 8000.0},
                formal=True,
                policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
            )

        monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _coarse_eval)
        monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fine_eval_race)

        expected_exc = PausedRun if late_mode == 'pause' else CancelledError
        with pytest.raises(expected_exc):
            opt.run_parametric_optimization(
                conds,
                output_dir=study_dir,
                variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
                bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
                parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
                port_template='full_open',
                arrangement='cross',
                method='sobol',
                n_init=3,
                n_iter=0,
                seed=7,
                fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0},
                workers=1,
            )

        # Disk MUST keep the concurrent K=2 completed state and summary target/max=2 (never overwritten to 1 or paused/cancelled)!
        reopened = read_record(study_dir / 'optimization.json')['body']
        assert reopened['status'] == 'completed'
        assert reopened['recommendation_revision'] == 2
        assert reopened['fine_check_config']['k_fine'] == 2
        assert reopened['fine_check_summary']['auto_budget_target'] == 2
        assert reopened['fine_check_summary']['auto_budget_max'] == 2
        assert reopened['fine_check_summary']['auto_checks_attempted'] == 2
        assert len(reopened['recommended_indices']) == 2
        pfc.audit_fine_check_evidence(study_dir, reopened, strict=True)

        # Resume preserves active K=2 config without failing budget validation!
        resumed = opt.resume_parametric_optimization(
            study_dir / 'optimization.json',
            output_dir=resume_dir,
            workers=1,
        )
        assert resumed['status'] == 'completed'
        assert resumed['fine_check_config']['k_fine'] == 2
        assert resumed['fine_check_summary']['auto_budget_target'] == 2
        assert resumed['fine_check_summary']['auto_checks_attempted'] == 2
        pfc.audit_fine_check_evidence(resume_dir, resumed, strict=True)

        # Continuing automatic fine checks on study_dir with K=3 advances cleanly to 3!
        rep3 = pfc.run_automatic_fine_checks(
            study_dir,
            fine_check={'enabled': True, 'k_fine': 3, 'max_extra_after_flips': 0},
            workers=1,
        )
        assert rep3['fine_check_summary']['auto_checks_attempted'] == 3
        assert rep3['recommendation_revision'] == 3
        pfc.audit_fine_check_evidence(study_dir, rep3, strict=True)


# ---------------------------------------------------------------------------
# 9. Astra r5 regression tests (H1 inlet outside-margin reject — fails on fee72c87)
# ---------------------------------------------------------------------------


def test_r5_h1_inlet_outside_margin_rejects_and_final_same_side_conflict(tmp_path, monkeypatch):
    """H1 (r5): Inlet Re outside margin is a normal reject/flip (not FineCheckEvidenceError or fatal_error); final same-side conflict still fails."""
    policy = {
        'allow_nu_re_extrapolation': False,
        'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0,
        'allow_df_speed_admission': False,
        'allow_calibration_transfer': False,
    }

    # 1. Unmodified production evidence for all four outside-margin inlet cases in both side orders.
    for fluid_a, fluid_b in (('air', 'water'), ('water', 'air')):
        cfg_snap = {'geometry': {'tpms': 'Gyroid'}, 'fluid_A': {'type': fluid_a}, 'fluid_B': {'type': fluid_b}}

        def _pair(air_val: float, water_val: float) -> tuple[float, float]:
            return (air_val, water_val) if fluid_a == 'air' else (water_val, air_val)

        air_inlet_kw = 'inlet_re_a' if fluid_a == 'air' else 'inlet_re_b'
        water_inlet_kw = 'inlet_re_b' if fluid_b == 'water' else 'inlet_re_a'
        inlet_cases = [
            ('air_inlet_350', _pair(500.0, 110.0), {air_inlet_kw: 350.0}),
            ('air_inlet_18000', _pair(500.0, 110.0), {air_inlet_kw: 18000.0}),
            ('water_inlet_70', _pair(500.0, 110.0), {water_inlet_kw: 70.0}),
            ('water_inlet_57000', _pair(500.0, 110.0), {water_inlet_kw: 57000.0}),
        ]
        for tag, pair_re, kw in inlet_cases:
            row_in, _, _, acc_in, admitted_in = _build_prod_applicability_evidence(
                *pair_re, fluid_a=fluid_a, fluid_b=fluid_b, **kw,
            )
            assert admitted_in is False
            assert acc_in['low_re_corners']['passed'] is False
            elig_in = pfc._recompute_condition_eligibility(
                row_in, f'{tag}_{fluid_a}_{fluid_b}', policy=policy, cfg_snap=cfg_snap,
            )
            assert (elig_in['formal_eligible'], elig_in['exploration_eligible']) == (False, False)
            assert bool(elig_in['unapproved_rejects'])

        # True same-side final extreme conflict: tampering final re_max to disagree with final outside_checks maximum MUST still fail!
        row_low, _, _, _, admitted_l = _build_prod_applicability_evidence(
            *_pair(500.0, 70.0), fluid_a=fluid_a, fluid_b=fluid_b,
        )
        assert admitted_l is True
        water_side = 'B' if fluid_b == 'water' else 'A'
        tampered_final = deepcopy(row_low)
        tampered_final['acceptance']['low_re_corners']['sides'][water_side]['re_max'] = 999.0
        with pytest.raises(pfc.FineCheckEvidenceError, match='disagrees with outside_checks maximum'):
            pfc._recompute_condition_eligibility(
                tampered_final, f'final_conflict_{fluid_a}_{fluid_b}', policy=policy, cfg_snap=cfg_snap,
            )

    # 2. End-to-end built-in automatic fine check with extrap.allow=True:
    # rounded coarse gets unmodified inlet-outside-margin reject (air inlet 350, final field 250..450) ->
    # records a flip, skips fine solve, re-opens cleanly, and NEVER writes failed/fatal_error!
    base_cfg = replace(
        _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth'),
        extrap=replace(_air_3d_config().extrap, allow=True),
    )
    conds = [('C1', base_cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}
    prod_inlet_row, prod_inlet_qual, prod_inlet_claims, prod_inlet_acc, _ = _build_prod_applicability_evidence(
        250.0, 110.0, fluid_a='air', fluid_b='water', re_a_rest=450.0, inlet_re_a=350.0,
    )
    assert prod_inlet_acc['low_re_corners']['passed'] is False
    assert prod_inlet_acc['low_re_corners']['sides']['A']['re_max'] == pytest.approx(450.0, rel=1e-9, abs=1e-9)

    study_dir = tmp_path / 'r5_h1_builtin_inlet_flip'
    stage_calls = {'rc': 0, 'fine': 0}

    def _coarse_ok(conditions, *, output_dir, **kwargs):
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    def _fine_stage_inlet_reject_on_rc(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = out_p.name.startswith('.staging_coarse_')
        if is_rc:
            stage_calls['rc'] += 1
        else:
            stage_calls['fine'] += 1
        res = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )
        if is_rc:
            bp = out_p / 'batch.json'
            doc = json.loads(bp.read_text(encoding='utf-8'))
            row = doc['conditions'][0]
            qual_for_batch = deepcopy(prod_inlet_qual)
            phases_e = qual_for_batch.get('physical', {}).get('balance', {}).get('energy', {}).get('phases', {})
            if 'A' in phases_e and isinstance(phases_e['A'], dict):
                phases_e['A']['advective_out_sum'] = -62000.0
            if 'B' in phases_e and isinstance(phases_e['B'], dict):
                phases_e['B']['advective_out_sum'] = 62000.0
            row['status'] = 'failed'
            row['stage'] = 'qualification'
            row['failure_kind'] = 'applicability'
            row['reason'] = 'ValueError: inlet air Re=350 outside margin'
            row['qualification'] = deepcopy(qual_for_batch)
            row['acceptance'] = deepcopy(prod_inlet_acc)
            row['claims'] = deepcopy(prod_inlet_claims)
            row['eligibility'] = deepcopy(prod_inlet_row['eligibility'])
            doc['status'] = 'failed'
            doc['stage'] = 'qualification'
            doc['reason'] = pfc._NORMAL_PHYSICAL_BATCH_FAILURE_REASON
            bp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
            mp = out_p / 'condition_001' / 'run' / 'metrics.json'
            mdoc = json.loads(mp.read_text(encoding='utf-8'))
            mdoc['source_result_id'] = qual_for_batch['source_result_id']
            mdoc['qualification'] = deepcopy(qual_for_batch)
            mp.write_text(json.dumps(mdoc, indent=2) + '\n', encoding='utf-8')
            res['status'] = 'failed'
        return res

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _coarse_ok)
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fine_stage_inlet_reject_on_rc)

    rep = opt.run_parametric_optimization(
        conds,
        output_dir=study_dir,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open',
        arrangement='cross',
        method='sobol',
        n_init=1,
        n_iter=0,
        seed=7,
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
        fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0},
        workers=1,
    )
    assert rep['status'] == 'completed'
    assert rep.get('stop_reason') != 'fatal_error'
    assert rep['recommendation_revision'] == 1
    assert rep['fine_checks']['0']['point_verification_status'] == 'flipped'
    assert stage_calls['rc'] == 1
    assert stage_calls['fine'] == 0
    reopened = read_record(study_dir / 'optimization.json')['body']
    assert reopened['status'] == 'completed'
    assert reopened['recommended_indices'] == []
    pfc.audit_fine_check_evidence(study_dir, reopened, strict=True)


@pytest.mark.parametrize(
    'case_tag,fluid_b,tampered_max,sync_all,break_key',
    [
        ('water_52000_claims_only', 'water', 52000.0, False, None),
        ('air_16500_claims_only', 'air', 16500.0, False, None),
        ('water_52000_all_synced', 'water', 52000.0, True, None),
        ('air_16500_all_synced', 'air', 16500.0, True, None),
        ('unit_mismatch', 'water', None, False, 'unit'),
        ('source_mismatch', 'water', None, False, 'source'),
        ('group_mismatch', 'water', None, False, 'group'),
    ],
)
def test_hardening_pr4c_r4_h2_nu_re_upper_margin_and_full_key_linkage(
    tmp_path, monkeypatch, case_tag, fluid_b, tampered_max, sync_all, break_key,
):
    """PR 4c r4 H2: Reject Nu Re upper-margin claims (water 52000, air 16500) and key mismatches; keep valid low-Re."""
    policy = {
        'allow_nu_re_extrapolation': False,
        'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0,
        'allow_df_speed_admission': False,
        'allow_calibration_transfer': False,
    }
    cfg_snap = {'geometry': {'tpms': 'Gyroid'}, 'fluid_A': {'type': 'air'}, 'fluid_B': {'type': fluid_b}}

    # Build unmodified production low-Re evidence (legal exploration control).
    re_b_low = 70.0 if fluid_b == 'water' else 350.0
    prod_row, _, _, _, admitted = _build_prod_applicability_evidence(
        500.0, re_b_low, fluid_a='air', fluid_b=fluid_b,
    )
    assert admitted is True
    ctrl = pfc._recompute_condition_eligibility(prod_row, f'ctrl_{case_tag}', policy=policy, cfg_snap=cfg_snap)
    assert (ctrl['formal_eligible'], ctrl['exploration_eligible']) == (False, True)

    bad_row = deepcopy(prod_row)
    target_rng = next(
        r for r in bad_row['claims']['ranges']
        if r.get('group') == 'final' and r.get('side') == 'B'
        and r.get('source', [None])[0] == 'nu_raw' and r.get('quantity') == 'Re'
    )
    target_oc = next(
        c for c in bad_row['acceptance']['low_re_corners']['outside_checks']
        if c.get('group') == 'final' and c.get('side') == 'B'
        and c.get('source', [None])[0] == 'nu_raw' and c.get('quantity') == 'Re'
    )
    if tampered_max is not None:
        target_rng['observed_max'] = float(tampered_max)
        if sync_all:
            target_oc['maximum'][0] = float(tampered_max)
            bad_row['acceptance']['low_re_corners']['sides']['B']['re_max'] = float(tampered_max)
            for ec in bad_row['acceptance'].get('extrapolation_checks') or ():
                if ec.get('side') == 'B' and ec.get('source', [None])[0] == 'nu_raw':
                    ec['maximum'][0] = float(tampered_max)
    elif break_key == 'unit':
        target_rng['unit'] = 'm/s'
    elif break_key == 'source':
        target_oc['source'] = ['nu', fluid_b, 'Diamond']
    elif break_key == 'group':
        target_oc['group'] = 'inlet'

    with pytest.raises(pfc.FineCheckEvidenceError):
        pfc._recompute_condition_eligibility(bad_row, f'bad_{case_tag}', policy=policy, cfg_snap=cfg_snap)

    # Also test end-to-end fine-check publish rejection on synthetic air B-side 16500 (Astra bounds.txt).
    if case_tag == 'air_16500_claims_only':
        study_dir = tmp_path / 'h2_air_16500_study'
        specs = {'formal': False, 'exploration': True, 'low_re_share': {'A': 0.0, 'B': 0.12}}
        _build_synthetic_study(
            study_dir,
            n_designs=1,
            coarse_specs={0: specs},
            allow_low_re_corners=True,
            max_low_re_heat_share=1.0,
            monkeypatch=monkeypatch,
        )
        before_bytes = (study_dir / 'optimization.json').read_bytes()

        def _tampered_air_16500(conditions, *, output_dir, **kwargs):
            out_p = Path(output_dir)
            pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
            res = _write_fake_batch(
                out_p, conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
                **specs,
                policy=pol,
            )
            if not out_p.name.startswith('.staging_coarse_'):
                bp = out_p / 'batch.json'
                doc = json.loads(bp.read_text(encoding='utf-8'))
                doc['conditions'][0]['claims']['ranges'][0]['observed_max'] = 16500.0
                bp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
            return res

        monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _tampered_air_16500)
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.verify_parametric_design(study_dir, 0, workers=1)
        assert (study_dir / 'optimization.json').read_bytes() == before_bytes


@pytest.mark.parametrize(
    'fault_mode',
    [
        'strictgone',
        'nugone',
        'checksGone',
        'reqGone',
        'execGone',
        'metricGone',
        'optstatus',
        'designstatus',
        'fullsolve',
    ],
)
def test_hardening_pr4c_r4_h4_missing_required_acceptance_qualification_and_optstatus(
    tmp_path, monkeypatch, fault_mode,
):
    """PR 4c r4 H4: Reject missing required acceptance/qualification fields and status contradictions before publish/export."""
    study_dir = tmp_path / f'h4_{fault_mode}'
    _build_synthetic_study(
        study_dir,
        n_designs=1,
        coarse_specs={0: {'formal': True, 'exploration': False}},
        monkeypatch=monkeypatch,
    )
    before_bytes = (study_dir / 'optimization.json').read_bytes()

    def _fault_batch(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        res = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy=pol,
        )
        if not out_p.name.startswith('.staging_coarse_'):
            bp = out_p / 'batch.json'
            doc = json.loads(bp.read_text(encoding='utf-8'))
            row = doc['conditions'][0]
            if fault_mode == 'strictgone':
                row['acceptance'].pop('strict_passed')
            elif fault_mode == 'nugone':
                row['acceptance'].pop('nu_re_extrapolated')
            elif fault_mode == 'checksGone':
                row['acceptance'].pop('extrapolation_checks')
            elif fault_mode == 'reqGone':
                row['qualification']['design'].pop('requirements')
            elif fault_mode == 'execGone':
                row['qualification']['design']['requirements'].pop('execution')
            elif fault_mode == 'metricGone':
                row['qualification']['design']['requirements'].pop('metrics')
            elif fault_mode == 'optstatus':
                row['qualification']['optimization']['status'] = 'failed'
            elif fault_mode == 'designstatus':
                row['qualification']['design']['status'] = 'rejected'
            elif fault_mode == 'fullsolve':
                row['qualification']['full_solve']['passed'] = False
            mp = out_p / row['metrics_file']
            mdoc = json.loads(mp.read_text(encoding='utf-8'))
            mdoc['qualification'] = row['qualification']
            mp.write_text(json.dumps(mdoc, indent=2) + '\n', encoding='utf-8')
            bp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        return res

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fault_batch)
    with pytest.raises(pfc.FineCheckEvidenceError):
        pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert (study_dir / 'optimization.json').read_bytes() == before_bytes
    assert read_record(study_dir / 'optimization.json')['body']['recommendation_revision'] == 0

    # Also prove tampering coarse batch on disk is rejected by audit and export.
    coarse_bp = study_dir / 'design_0000' / 'batch.json'
    orig_coarse = coarse_bp.read_bytes()
    cdoc = json.loads(orig_coarse.decode('utf-8'))
    crow = cdoc['conditions'][0]
    coarse_mp = study_dir / 'design_0000' / crow['metrics_file']
    orig_cmet = coarse_mp.read_bytes()
    if fault_mode == 'strictgone':
        crow['acceptance'].pop('strict_passed')
    elif fault_mode == 'nugone':
        crow['acceptance'].pop('nu_re_extrapolated')
    elif fault_mode == 'checksGone':
        crow['acceptance'].pop('extrapolation_checks')
    elif fault_mode == 'reqGone':
        crow['qualification']['design'].pop('requirements')
    elif fault_mode == 'execGone':
        crow['qualification']['design']['requirements'].pop('execution')
    elif fault_mode == 'metricGone':
        crow['qualification']['design']['requirements'].pop('metrics')
    elif fault_mode == 'optstatus':
        crow['qualification']['optimization']['status'] = 'failed'
    elif fault_mode == 'designstatus':
        crow['qualification']['design']['status'] = 'rejected'
    elif fault_mode == 'fullsolve':
        crow['qualification']['full_solve']['passed'] = False
    cmet = json.loads(orig_cmet.decode('utf-8'))
    cmet['qualification'] = crow['qualification']
    coarse_mp.write_text(json.dumps(cmet, indent=2) + '\n', encoding='utf-8')
    coarse_bp.write_text(json.dumps(cdoc, indent=2) + '\n', encoding='utf-8')
    rep = json.loads(before_bytes.decode('utf-8'))
    with pytest.raises(pfc.FineCheckEvidenceError):
        pfc.audit_fine_check_evidence(study_dir, rep, strict=True)
    with pytest.raises(pfc.FineCheckEvidenceError):
        export_pareto_data(rep, tmp_path / f'{fault_mode}.csv', study_dir=study_dir)


def test_hardening_pr4c_r4_h5_fake_exhaustion_rejected_bo_and_sobol(tmp_path, monkeypatch):
    """PR 4c r4 H5: Multi-field fake candidate_pool_exhausted with surviving > 0 or broken pool conservation is rejected."""
    # 1. Build a real completed 4-design Sobol study (n_init=2, n_iter=2, q=1) to construct truncated fake exhaustions.
    study_sobol = tmp_path / 'h5_sobol_base'
    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}

    def _ok_coarse(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {
                'Q_hot': 60000.0 + idx * 1500.0,
                'Q_cold': 60000.0 + idx * 1500.0,
                'dP_A': 12000.0 + idx * 1000.0,
                'dP_B': 8000.0,
            },
            formal=True,
            policy=pol,
        )

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _ok_coarse)
    opt.run_parametric_optimization(
        conds,
        output_dir=study_sobol,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open',
        arrangement='cross',
        method='sobol',
        n_init=2,
        n_iter=2,
        q_batch=1,
        seed=11,
        workers=1,
    )
    rep_s = json.loads((study_sobol / 'optimization.json').read_text(encoding='utf-8'))

    # Construct a fake BO-shaped truncation where pool_feasible=0 contradicts rounds[-1].surviving=2381 and pool_total=2560.
    fake_bo = deepcopy(rep_s)
    fake_bo['history'] = fake_bo['history'][:2]
    fake_bo['proposals'] = []
    fake_bo['n_evaluated'] = fake_bo['n_usable'] = fake_bo['n_coarse_formal'] = 2
    fake_bo['n_feasible'] = sum(int(r['feasible']) for r in fake_bo['history'])
    fake_bo['stop_reason'] = 'candidate_pool_exhausted'
    fake_bo['iteration'] = 1
    fake_bo['method'] = 'qlognehvi'
    fake_bo['analytic_prescreen']['iterations'] = [{
        'iteration': 1,
        'pool_total': 2560,
        'pool_feasible': 0,
        'excluded_dedupe': 0,
        'excluded_failure_radius': 0,
        'excluded_analytic': 179,
        'rejection_counts': {
            'bounds_cell_grid_mass_vol': 179,
            'speed': 0,
            'l1c_inlet_re': 0,
            'l1a_air_df': 0,
            'l1b_rounded': 0,
        },
        'replaced_feasible': 0,
        'rounds_used': 1,
        'rounds': [{
            'round': 1,
            'generated': 2560,
            'excluded_dedupe': 0,
            'excluded_failure_radius': 0,
            'excluded_analytic': 179,
            'rejection_counts': {
                'bounds_cell_grid_mass_vol': 179,
                'speed': 0,
                'l1c_inlet_re': 0,
                'l1a_air_df': 0,
                'l1b_rounded': 0,
            },
            'surviving': 2381,
        }],
        'has_feasible_anchors': True,
        'exclusion_ratio': 179 / 2560,
    }]
    fake_bo['analytic_prescreen']['rejection_counts'] = {
        stage: int(fake_bo['analytic_prescreen']['initial']['rejection_counts'][stage])
        + (179 if stage == 'bounds_cell_grid_mass_vol' else 0)
        for stage in fake_bo['analytic_prescreen']['initial']['rejection_counts']
    }
    fake_bo['analytic_prescreen']['total_tested'] = (
        fake_bo['analytic_prescreen']['initial']['seed_tested']
        + fake_bo['analytic_prescreen']['initial']['sobol_tested']
        + 2560
    )
    fake_bo['analytic_prescreen']['total_excluded_analytic'] = (
        fake_bo['analytic_prescreen']['initial']['seed_excluded_analytic']
        + fake_bo['analytic_prescreen']['initial']['sobol_excluded_analytic']
        + 179
    )
    fake_bo['analytic_prescreen']['analytic_exclusion_ratio'] = (
        fake_bo['analytic_prescreen']['total_excluded_analytic']
        / fake_bo['analytic_prescreen']['total_tested']
    )
    pfc.apply_parametric_recommendations(fake_bo)
    frz_bo = json.loads((study_sobol / 'optimization-input.json').read_text(encoding='utf-8'))
    frz_bo['method'] = 'qlognehvi'

    with pytest.raises(pfc.FineCheckEvidenceError, match='surviving|pool_total'):
        pfc.audit_fine_check_evidence(study_sobol, fake_bo, frozen=frz_bo, strict=True)

    # Even if rounds[-1].surviving is also forged to 0 without fixing generated/excluded counts, conservation rejects it!
    fake_bo_zero_surv = deepcopy(fake_bo)
    fake_bo_zero_surv['analytic_prescreen']['iterations'][0]['rounds'][0]['surviving'] = 0
    with pytest.raises(pfc.FineCheckEvidenceError, match='breakdown|pool_total'):
        pfc.audit_fine_check_evidence(study_sobol, fake_bo_zero_surv, frozen=frz_bo, strict=True)

    # 2. Sobol fake exhaustion: pool_feasible=0 while excluded_dedupe + excluded_analytic + pool_feasible != pool_total.
    fake_sobol = deepcopy(rep_s)
    fake_sobol['history'] = fake_sobol['history'][:2]
    fake_sobol['proposals'] = []
    fake_sobol['n_evaluated'] = fake_sobol['n_usable'] = fake_sobol['n_coarse_formal'] = 2
    fake_sobol['n_feasible'] = sum(int(r['feasible']) for r in fake_sobol['history'])
    fake_sobol['stop_reason'] = 'candidate_pool_exhausted'
    fake_sobol['iteration'] = 1
    fake_sobol['analytic_prescreen']['iterations'] = [{
        **fake_sobol['analytic_prescreen']['iterations'][0],
        'pool_feasible': 0,
    }]
    fake_sobol['analytic_prescreen']['total_tested'] = (
        fake_sobol['analytic_prescreen']['initial']['seed_tested']
        + fake_sobol['analytic_prescreen']['initial']['sobol_tested']
        + fake_sobol['analytic_prescreen']['iterations'][0]['pool_total']
    )
    fake_sobol['analytic_prescreen']['total_excluded_analytic'] = (
        fake_sobol['analytic_prescreen']['initial']['seed_excluded_analytic']
        + fake_sobol['analytic_prescreen']['initial']['sobol_excluded_analytic']
        + fake_sobol['analytic_prescreen']['iterations'][0]['excluded_analytic']
    )
    fake_sobol['analytic_prescreen']['analytic_exclusion_ratio'] = (
        fake_sobol['analytic_prescreen']['total_excluded_analytic']
        / fake_sobol['analytic_prescreen']['total_tested']
    )
    pfc.apply_parametric_recommendations(fake_sobol)
    with pytest.raises(pfc.FineCheckEvidenceError, match='sobol|pool_total'):
        pfc.audit_fine_check_evidence(study_sobol, fake_sobol, strict=True)


@pytest.mark.parametrize('method_name', ['sobol', 'qlognehvi'])
def test_hardening_pr4c_r4_m1_exhausted_pause_in_fine_check_resumes_cleanly(tmp_path, monkeypatch, method_name):
    """PR 4c r4 Medium 1: Real candidate_pool_exhausted + PausedRun in fine stage resumes without duplicate failed round."""
    if method_name == 'qlognehvi':
        pytest.importorskip('botorch')
    from tm1.applications.optimization.parametric_space import ParametricSpace
    from tm1.run_control.paused_run import PausedRun

    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}
    real_screen = ParametricSpace.screen_candidates_with_stats

    eval_count = {'n': 0}

    def _exhaust_after_3(self, x_mat, **kw):
        if eval_count['n'] >= 3:
            n_rows = int(np.asarray(x_mat).shape[0])
            mask = np.zeros(n_rows, dtype=bool)
            return mask, {
                'rejection_counts': {
                    'bounds_cell_grid_mass_vol': n_rows,
                    'speed': 0,
                    'l1c_inlet_re': 0,
                    'l1a_air_df': 0,
                    'l1b_rounded': 0,
                },
                'stage_codes': np.ones(n_rows, dtype=np.int8),
                'scalar_fallback_count': 0,
                'n_total': n_rows,
            }
        return real_screen(self, x_mat, **kw)

    def _coarse_eval(conditions, *, output_dir, **kwargs):
        eval_count['n'] += 1
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy=pol,
        )

    def _fine_pause(conditions, *, output_dir, **kwargs):
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy=pol,
        )
        raise PausedRun(Path(output_dir) / 'batch.json')

    def _fine_ok(conditions, *, output_dir, **kwargs):
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy=pol,
        )

    src_dir = tmp_path / f'm1_src_{method_name}'
    dst_dir = tmp_path / f'm1_dst_{method_name}'
    monkeypatch.setattr(ParametricSpace, 'screen_candidates_with_stats', _exhaust_after_3)
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _coarse_eval)
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fine_pause)

    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=src_dir,
            variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            port_template='full_open',
            arrangement='cross',
            method=method_name,
            n_init=2,
            n_iter=2,
            q_batch=1,
            seed=7,
            workers=1,
            fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0},
        )
    paused_doc = read_record(src_dir / 'optimization.json')['body']
    assert paused_doc['status'] == 'paused'
    assert paused_doc['stage'] == 'fine_check'
    assert paused_doc['stop_reason'] == 'candidate_pool_exhausted'
    assert [it['iteration'] for it in paused_doc['analytic_prescreen']['iterations']] == [1, 2]

    eval_count['n'] = 0
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fine_ok)
    resumed = opt.resume_parametric_optimization(src_dir / 'optimization.json', output_dir=dst_dir, workers=1)
    assert resumed['status'] == 'completed'
    assert resumed['stop_reason'] == 'candidate_pool_exhausted'
    assert resumed['recommendation_revision'] == 1
    assert [it['iteration'] for it in resumed['analytic_prescreen']['iterations']] == [1, 2]
    assert len(resumed['recommended_indices']) == 1
    pfc.audit_fine_check_evidence(dst_dir, resumed, strict=True)
    assert read_record(dst_dir / 'optimization.json')['body']['status'] == 'completed'
    assert export_pareto_data(resumed, tmp_path / f'm1_{method_name}.csv', study_dir=dst_dir)['n_recommended'] == 1


def test_hardening_pr4c_r4_m2_coarse_ranking_mirror_rejects_1ulp_tamper(tmp_path, monkeypatch):
    """PR 4c r4 Medium 2: 1-ULP tamper on coarse history objectives is rejected by audit, publish, read_record, and export."""
    study_dir = tmp_path / 'h_m2_coarse_tie'
    coarse_specs = {
        0: {'Q_cold': 60000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
        1: {'Q_cold': 60000.0, 'dP_A': 12000.0, 'formal': True, 'exploration': False},
    }
    _build_synthetic_study(study_dir, n_designs=2, coarse_specs=coarse_specs, monkeypatch=monkeypatch)

    def ok_batch(conditions, *, output_dir, **kwargs):
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy=pol,
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', ok_batch)
    opt_p = study_dir / 'optimization.json'
    orig_bytes = opt_p.read_bytes()
    orig_doc = json.loads(orig_bytes.decode('utf-8'))
    assert orig_doc['coarse_pareto_indices'] == [0, 1]

    # Case 1: Unsynced 1-ULP tamper on history[0].objectives.U (Astra bounds.txt:79-88).
    tampered = deepcopy(orig_doc)
    v0 = float(tampered['history'][0]['objectives']['U'])
    tampered['history'][0]['objectives']['U'] = float(np.nextafter(v0, np.inf))
    opt_p.write_text(json.dumps(tampered, indent=2) + '\n', encoding='utf-8')
    tampered_bytes = opt_p.read_bytes()

    with pytest.raises(pfc.FineCheckEvidenceError, match='history objectives'):
        pfc.audit_fine_check_evidence(study_dir, tampered, strict=True)
    with pytest.raises(pfc.FineCheckEvidenceError, match='history objectives'):
        pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert opt_p.read_bytes() == tampered_bytes
    with pytest.raises(pfc.FineCheckEvidenceError):
        read_record(opt_p)
    with pytest.raises(pfc.FineCheckEvidenceError):
        export_pareto_data(tampered, tmp_path / 'm2_unsynced.csv', study_dir=study_dir)

    # Case 2: Synced 1-ULP tamper (coarse_pareto_indices flipped to [0]) is also rejected.
    tampered_sync = deepcopy(tampered)
    pfc.apply_parametric_recommendations(tampered_sync)
    assert tampered_sync['coarse_pareto_indices'] == [0]
    opt_p.write_text(json.dumps(tampered_sync, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(pfc.FineCheckEvidenceError, match='history objectives'):
        pfc.audit_fine_check_evidence(study_dir, tampered_sync, strict=True)

    # Restore clean study and confirm normal single publish works cleanly.
    opt_p.write_bytes(orig_bytes)
    rep = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep['coarse_pareto_indices'] == [0, 1]
    assert read_record(opt_p)['body']['recommendation_revision'] == 1


def test_hardening_pr4c_r4_m3_load_design_retains_audited_low_re_share_without_cache(tmp_path, monkeypatch):
    """PR 4c r4 Medium 3: load_design reads distinct audited low-Re shares without eligibility.low_re_heat_share cache."""
    study_dir = tmp_path / 'h_m3_noshare'
    coarse_share = {'A': 0.01, 'B': 0.12}
    rounded_coarse_share = {'A': 0.015, 'B': 0.14}
    fine_share = {'A': 0.02, 'B': 0.17}
    coarse_specs = {'formal': False, 'exploration': True, 'low_re_share': coarse_share}
    _build_synthetic_study(
        study_dir,
        n_designs=1,
        coarse_specs={0: coarse_specs},
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
        monkeypatch=monkeypatch,
    )

    def _batch_without_share_cache(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rounded_coarse = conditions[0][1].solver.Nx == 8
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        res = _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 60000.0, 'Q_cold': 60000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=False,
            exploration=True,
            low_re_share=(rounded_coarse_share if is_rounded_coarse else fine_share),
            policy=pol,
        )
        bp = out_p / 'batch.json'
        doc = json.loads(bp.read_text(encoding='utf-8'))
        doc['conditions'][0]['eligibility'].pop('low_re_heat_share', None)
        bp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        return res

    # Also remove cached low_re_heat_share from the raw coarse batch.json.
    coarse_bp = study_dir / 'design_0000' / 'batch.json'
    cdoc = json.loads(coarse_bp.read_text(encoding='utf-8'))
    cdoc['conditions'][0]['eligibility'].pop('low_re_heat_share', None)
    coarse_bp.write_text(json.dumps(cdoc, indent=2) + '\n', encoding='utf-8')

    # Before fine check: loading coarse reads the audited raw-coarse share without cache.
    loaded_raw_coarse = job_mod.load_design(study_dir, 0, ComputeConfig().to_dict(), condition_id='C1', grid='coarse')
    assert loaded_raw_coarse['low_re_heat_share'] == coarse_share

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _batch_without_share_cache)
    rep = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep['recommended_indices'] == [0]

    loaded_fine = job_mod.load_design(study_dir, 0, ComputeConfig().to_dict(), condition_id='C1', grid='fine')
    loaded_coarse = job_mod.load_design(study_dir, 0, ComputeConfig().to_dict(), condition_id='C1', grid='coarse')
    expected_post_coarse = (
        coarse_share
        if rep['fine_checks']['0']['rounding']['same_as_raw']
        else rounded_coarse_share
    )
    assert loaded_fine['low_re_heat_share'] == fine_share
    assert loaded_coarse['low_re_heat_share'] == expected_post_coarse

    csv_p = tmp_path / 'm3_noshare.csv'
    export_pareto_data(rep, csv_p, study_dir=study_dir)
    rows = list(csv.DictReader(csv_p.open(encoding='utf-8-sig')))
    assert float(rows[0]['fine_low_re_heat_share_A']) == pytest.approx(0.02)
    assert float(rows[0]['fine_low_re_heat_share_B']) == pytest.approx(0.17)


def test_hardening_pr4c_r4_low1_two_condition_fixture_and_side_load(tmp_path, monkeypatch):
    """PR 4c r4 Low 1: Two-condition fixture works without UnboundLocalError and distinguishes per-condition and per-grid shares."""
    study_dir = tmp_path / 'h_low1_twoconds'
    conds = [
        ('C1', _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth'), 0.877528, 1.211560),
        ('C2', _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth'), 0.950000, 1.350000),
    ]
    coarse_by_cid = {'C1': {'A': 0.01, 'B': 0.11}, 'C2': {'A': 0.02, 'B': 0.13}}
    rounded_coarse_by_cid = {'C1': {'A': 0.015, 'B': 0.125}, 'C2': {'A': 0.025, 'B': 0.145}}
    fine_by_cid = {'C1': {'A': 0.03, 'B': 0.15}, 'C2': {'A': 0.04, 'B': 0.19}}
    coarse_specs = {
        0: {'formal': False, 'exploration': True, 'low_re_share': coarse_by_cid},
    }
    _build_synthetic_study(
        study_dir,
        n_designs=1,
        conds=conds,
        coarse_specs=coarse_specs,
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
        monkeypatch=monkeypatch,
    )

    # Before fine check, raw coarse per-condition shares load distinctly.
    for cid in ('C1', 'C2'):
        loaded_raw = job_mod.load_design(study_dir, 0, ComputeConfig().to_dict(), condition_id=cid, grid='coarse')
        assert loaded_raw['low_re_heat_share'] == coarse_by_cid[cid]

    def _two_cond_fine(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rounded_coarse = conditions[0][1].solver.Nx == 8
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            out_p,
            conditions,
            metrics_fn=lambda cid, c, ma, mb: {
                'Q_hot': 60000.0 if cid == 'C1' else 66000.0,
                'Q_cold': 60000.0 if cid == 'C1' else 66000.0,
                'dP_A': 12000.0 if cid == 'C1' else 13500.0,
                'dP_B': 8000.0 if cid == 'C1' else 9200.0,
            },
            formal=False,
            exploration=True,
            low_re_share=(rounded_coarse_by_cid if is_rounded_coarse else fine_by_cid),
            policy=pol,
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _two_cond_fine)
    rep = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep['recommended_indices'] == [0]
    pfc.audit_fine_check_evidence(study_dir, rep, strict=True)
    assert read_record(study_dir / 'optimization.json')['body']['recommended_indices'] == [0]
    post_coarse_by_cid = (
        coarse_by_cid
        if rep['fine_checks']['0']['rounding']['same_as_raw']
        else rounded_coarse_by_cid
    )
    for cid in ('C1', 'C2'):
        for grid_name, exp_map in (('coarse', post_coarse_by_cid), ('fine', fine_by_cid)):
            loaded = job_mod.load_design(study_dir, 0, ComputeConfig().to_dict(), condition_id=cid, grid=grid_name)
            assert loaded['condition_id'] == cid
            assert loaded['grid'] == grid_name
            assert loaded['low_re_heat_share'] == exp_map[cid]


def _make_cross_side_nu_row(
    *,
    low_re_side: str,
    other_status: str,
    other_re_max: float,
    same_side_re_max: float | None = None,
    low_re_fluid: str = 'water',
    other_fluid: str = 'air',
    formal_override: bool | None = None,
    expl_override: bool | None = None,
) -> dict:
    """Build a JSON-independent completed condition row for cross-side and same-side low-Re tests."""
    bounds_map = {'air': (400.0, 16000.0), 'water': (90.0, 51000.0)}
    lr_lo, lr_hi = bounds_map[low_re_fluid]
    oth_lo, oth_hi = bounds_map[other_fluid]
    other_side = 'A' if low_re_side == 'B' else 'B'
    lr_obs_min = 0.06 * lr_lo
    lr_obs_max = 1293.8470933777146 if same_side_re_max is None else float(same_side_re_max)
    oth_obs_min = 4146.776216626771 if other_fluid == 'air' else 500.0

    outside_checks = [
        {
            'group': 'final',
            'side': low_re_side,
            'source': [src, low_re_fluid, 'Gyroid'],
            'quantity': 'Re',
            'unit': '-',
            'status': 'outside_limit',
            'bounds': [lr_lo, lr_hi],
            'allowed_bounds': [0.9 * lr_lo, 1.1 * lr_hi],
            'minimum': [lr_obs_min, [0, 0, 0]],
            'maximum': [lr_obs_max, [1, 1, 1]],
        }
        for src in ('nu_raw', 'nu')
    ]
    ranges = [
        {
            'group': 'final',
            'side': other_side,
            'source': [src, other_fluid, 'Gyroid'],
            'quantity': 'Re',
            'unit': '-',
            'status': other_status,
            'observed_min': oth_obs_min,
            'observed_max': float(other_re_max),
            'allowed_min': 0.9 * oth_lo,
            'allowed_max': 1.1 * oth_hi,
            'extrapolated': True,
            'study_exception': False,
        }
        for src in ('nu_raw', 'nu')
    ] + [
        {
            'group': 'final',
            'side': low_re_side,
            'source': [src, low_re_fluid, 'Gyroid'],
            'quantity': 'Re',
            'unit': '-',
            'status': 'outside_limit',
            'observed_min': lr_obs_min,
            'observed_max': lr_obs_max,
            'allowed_min': 0.9 * lr_lo,
            'allowed_max': 1.1 * lr_hi,
            'extrapolated': True,
            'study_exception': True,
        }
        for src in ('nu_raw', 'nu')
    ]
    sides_info = {
        other_side: {
            'fluid': other_fluid,
            're_lower': oth_lo,
            're_min': oth_obs_min,
            're_max': float(other_re_max),
            'cells_below': 0,
            'cells': 1000,
            'heat_share': 0.0,
            'hv_max_relative_error': 0.0,
        },
        low_re_side: {
            'fluid': low_re_fluid,
            're_lower': lr_lo,
            're_min': lr_obs_min,
            're_max': lr_obs_max,
            'cells_below': 20,
            'cells': 1000,
            'heat_share': 0.04462063234729076,
            'hv_max_relative_error': 0.0,
        },
    }
    qualification = {
        'definition': 'result_qualification_v1',
        'source_result_id': 'res-cross-side',
        'execution': {'passed': True},
        'convergence': {'passed': True},
        'physical': {'passed': True},
        'applicability': {'passed': False, 'checks': []},
        'metrics': {'passed': True},
        'model_scope': {'passed': True},
        'design': {
            'eligible': False,
            'status': 'rejected',
            'reasons': ['applicability'],
            'requirements': {
                'execution': True,
                'convergence': True,
                'physical': True,
                'applicability': False,
                'metrics': True,
                'model_scope': True,
                'full_solve': True,
                'calibration_transfer': True,
            },
        },
        'optimization': {
            'passed': False,
            'status': 'failed',
            'reasons': ['applicability'],
            'deferred': [],
        },
    }
    claims = {'ranges': ranges, 'extrapolated': True}
    acceptance = {
        'passed': True,
        'strict_passed': False,
        'nu_re_extrapolated': True,
        'extrapolation_checks': json.loads(json.dumps(outside_checks)),
        'low_re_corners': {
            'passed': True,
            'max_heat_share': 1.0,
            'sides': sides_info,
            'reasons': [],
            'outside_checks': outside_checks,
        },
        'calibration_transfer': None,
    }
    df_meta = {
        'A': {'mode': 'cfd_smooth', 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
        'B': {'mode': 'cfd_smooth', 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
    }
    field_meta = {
        'parameters': {
            'df_application': df_meta,
            'df_mode': 'cfd_smooth',
            'tpms_type': 'Gyroid',
            'fluid_type_A': other_fluid if other_side == 'A' else low_re_fluid,
            'fluid_type_B': low_re_fluid if low_re_side == 'B' else other_fluid,
        },
        'df_metadata': {},
    }
    from tm1.postprocess.verification_policy import detect_transfer_and_extrapolation_flags

    elig = detect_transfer_and_extrapolation_flags(
        field_meta,
        qualification,
        claims,
        acceptance,
        max_low_re_heat_share_cap=1.0,
        allow_low_re_within_margin=True,
    )
    if formal_override is not None:
        elig['formal_eligible'] = formal_override
    if expl_override is not None:
        elig['exploration_eligible'] = expl_override
    return json.loads(json.dumps({
        'condition_id': 'G10',
        'status': 'completed',
        'stage': 'qualification',
        'df_mode': 'cfd_smooth',
        'df_application': df_meta,
        'df_metadata': {},
        'drag_sources': df_meta,
        'qualification': qualification,
        'claims': claims,
        'acceptance': acceptance,
        'eligibility': elig,
    }))


def test_hardening_r2_h1_cross_side_low_re_and_real_design21(tmp_path, monkeypatch):
    """Hardening r2 High 1: Cross-side low-Re + other-side high-Re rejection passes; real contradictions and promoted flags reject."""
    policy = {
        'allow_nu_re_extrapolation': False,
        'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0,
        'allow_df_speed_admission': False,
        'allow_calibration_transfer': True,
    }

    # 1. All 8 cross-side and same-side cases (mirrors Astra r1 High 1 matrix).
    # Case 1: A high-Re within_margin unapproved + B low-Re admitted (exact design 21 geometry) -> PASS, unpromoted.
    row1 = _make_cross_side_nu_row(low_re_side='B', other_status='within_margin', other_re_max=16856.187871246642)
    res1 = pfc._recompute_condition_eligibility(row1, 'case1_design21_shape', policy=policy)
    assert res1['formal_eligible'] is False
    assert res1['exploration_eligible'] is False
    assert 'low_re_corners' in res1['exceptions_used']
    assert any(r.startswith('unapproved_extrapolation:final:A:') for r in res1['unapproved_rejects'])

    # Case 2: Same as case 1, tampered exploration_eligible=True or formal_eligible=True -> REJECT.
    for bad_kw in ({'expl_override': True}, {'formal_override': True}):
        row2 = _make_cross_side_nu_row(
            low_re_side='B', other_status='within_margin', other_re_max=16856.187871246642, **bad_kw,
        )
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc._recompute_condition_eligibility(row2, 'case2_tampered_elig', policy=policy)

    # Case 3: A high-Re outside_limit unapproved + B low-Re admitted -> PASS, unpromoted.
    row3 = _make_cross_side_nu_row(low_re_side='B', other_status='outside_limit', other_re_max=18500.0)
    res3 = pfc._recompute_condition_eligibility(row3, 'case3_other_outside', policy=policy)
    assert res3['formal_eligible'] is False
    assert res3['exploration_eligible'] is False

    # Case 4: Same as case 3, tampered exploration_eligible=True -> REJECT.
    row4 = _make_cross_side_nu_row(
        low_re_side='B', other_status='outside_limit', other_re_max=18500.0, expl_override=True,
    )
    with pytest.raises(pfc.FineCheckEvidenceError):
        pfc._recompute_condition_eligibility(row4, 'case4_other_outside_tamper', policy=policy)

    # Case 5: Swapped sides (A low-Re admitted + B high-Re within_margin unapproved) -> PASS, unpromoted.
    row5 = _make_cross_side_nu_row(
        low_re_side='A', other_status='within_margin', other_re_max=52500.0,
        low_re_fluid='air', other_fluid='water',
    )
    res5 = pfc._recompute_condition_eligibility(row5, 'case5_swapped_sides', policy=policy)
    assert res5['formal_eligible'] is False
    assert res5['exploration_eligible'] is False
    assert any(r.startswith('unapproved_extrapolation:final:B:') for r in res5['unapproved_rejects'])

    # Case 6: Swapped sides with tampered exploration_eligible=True -> REJECT.
    row6 = _make_cross_side_nu_row(
        low_re_side='A', other_status='within_margin', other_re_max=52500.0,
        low_re_fluid='air', other_fluid='water', expl_override=True,
    )
    with pytest.raises(pfc.FineCheckEvidenceError):
        pfc._recompute_condition_eligibility(row6, 'case6_swapped_tamper', policy=policy)

    # Case 7: Real same-side contradiction on B (low-Re admitted on B AND B re_max > 51000) -> REJECT.
    row7 = _make_cross_side_nu_row(
        low_re_side='B', other_status='within_margin', other_re_max=16856.187871246642, same_side_re_max=52000.0,
    )
    with pytest.raises(pfc.FineCheckEvidenceError, match='not pure low-Re|upper Re limit'):
        pfc._recompute_condition_eligibility(row7, 'case7_same_side_B_contradiction', policy=policy)

    # Case 8: Real same-side contradiction on A (low-Re admitted on A AND A re_max > 16000) -> REJECT.
    row8 = _make_cross_side_nu_row(
        low_re_side='A', other_status='within_margin', other_re_max=52500.0,
        low_re_fluid='air', other_fluid='water', same_side_re_max=16500.0,
    )
    with pytest.raises(pfc.FineCheckEvidenceError, match='not pure low-Re|upper Re limit'):
        pfc._recompute_condition_eligibility(row8, 'case8_same_side_A_contradiction', policy=policy)

    # 2. End-to-end study with a cross-side row on coarse design 1: audit, verify_parametric_design, read_record, export all pass.
    study_dir = tmp_path / 'r2_h1_e2e'
    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}

    def _coarse_handler(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        res = _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {
                'Q_hot': 62000.0 + idx * 1000.0,
                'Q_cold': 62000.0 + idx * 1000.0,
                'dP_A': 12000.0,
                'dP_B': 8000.0,
            },
            formal=(idx == 0),
            exploration=False,
            policy=pol,
        )
        if idx == 1:
            bp = Path(output_dir) / 'batch.json'
            bdoc = json.loads(bp.read_text(encoding='utf-8'))
            cross_row = _make_cross_side_nu_row(
                low_re_side='B', other_status='within_margin', other_re_max=16856.187871246642,
                low_re_fluid='air', other_fluid='air',
            )
            c0 = bdoc['conditions'][0]
            cross_row['qualification']['source_result_id'] = c0['qualification']['source_result_id']
            for k in ('qualification', 'claims', 'acceptance', 'eligibility', 'df_application', 'df_metadata', 'drag_sources'):
                c0[k] = cross_row[k]
            bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
            mp = Path(output_dir) / c0['metrics_file']
            mdoc = json.loads(mp.read_text(encoding='utf-8'))
            mdoc['qualification'] = cross_row['qualification']
            mp.write_text(json.dumps(mdoc, indent=2) + '\n', encoding='utf-8')
            res['conditions'][0]['eligibility'] = cross_row['eligibility']
            res['summaries']['C1']['eligibility'] = cross_row['eligibility']
            res['summaries']['C1']['acceptance'] = cross_row['acceptance']
        return res

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _coarse_handler)
    opt.run_parametric_optimization(
        conds,
        output_dir=study_dir,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open',
        arrangement='cross',
        method='sobol',
        n_init=2,
        n_iter=0,
        q_batch=1,
        seed=5,
        workers=1,
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
    )
    opt_rep = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
    assert opt_rep['history'][1]['coarse_formal_eligible'] is False
    assert opt_rep['history'][1]['coarse_exploration_eligible'] is False
    pfc.audit_fine_check_evidence(study_dir, opt_rep, strict=True)
    assert opt.validate_completed_parametric_archive(study_dir)['status'] == 'completed'
    assert read_record(study_dir / 'optimization.json')['body']['status'] == 'completed'
    assert export_pareto_data(opt_rep, tmp_path / 'r2_h1.csv', study_dir=study_dir)['n_usable'] == 2


@pytest.mark.parametrize('method_name', ['sobol', 'qlognehvi'])
def test_hardening_r2_h2_fake_exhaustion_before_expansion_and_unified_prescreen(tmp_path, monkeypatch, method_name):
    """Hardening r2 High 2: Resume, scalar validator, and strict audit reject premature fake exhaustion and stage count drift."""
    import shutil
    if method_name == 'qlognehvi':
        pytest.importorskip('botorch')

    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}

    def _ok_coarse(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {
                'Q_hot': 60000.0 + idx * 1500.0,
                'Q_cold': 60000.0 + idx * 1500.0,
                'dP_A': 12000.0 + idx * 500.0,
                'dP_B': 8000.0,
            },
            formal=True,
            policy=pol,
        )

    base_dir = tmp_path / f'r2_h2_base_{method_name}'
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _ok_coarse)
    opt.run_parametric_optimization(
        conds,
        output_dir=base_dir,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open',
        arrangement='cross',
        method=method_name,
        n_init=2,
        n_iter=2,
        q_batch=1,
        seed=13,
        workers=1,
    )

    # 1. Fake premature exhaustion (Sobol pool_total=1; BO 1-round pool_total=2560) with otherwise self-consistent counts.
    fake_ex_dir = tmp_path / f'r2_h2_fake_ex_{method_name}'
    shutil.copytree(base_dir, fake_ex_dir)
    doc = json.loads((fake_ex_dir / 'optimization.json').read_text(encoding='utf-8'))
    doc['history'] = doc['history'][:3]
    doc['proposals'] = doc['proposals'][:1]
    doc['n_evaluated'] = doc['n_usable'] = doc['n_coarse_formal'] = 3
    doc['n_feasible'] = sum(int(r['feasible']) for r in doc['history'])
    doc['usable_fraction'] = 1.0
    doc['stop_reason'] = 'candidate_pool_exhausted'
    doc['iteration'] = 2
    it1 = deepcopy(doc['analytic_prescreen']['iterations'][0])
    if method_name == 'sobol':
        fake_it2 = {
            'iteration': 2,
            'pool_total': 1,
            'pool_feasible': 0,
            'excluded_dedupe': 0,
            'excluded_failure_radius': 0,
            'excluded_analytic': 1,
            'rejection_counts': {
                'bounds_cell_grid_mass_vol': 1,
                'speed': 0,
                'l1c_inlet_re': 0,
                'l1a_air_df': 0,
                'l1b_rounded': 0,
            },
            'rounds_used': 1,
            'exclusion_ratio': 1.0,
            'prescreen_elapsed_s': 0.0,
            'fit_elapsed_s': 0.0,
            'acq_elapsed_s': 0.0,
        }
    else:
        fake_it2 = {
            'iteration': 2,
            'pool_total': 2560,
            'pool_feasible': 0,
            'excluded_dedupe': 0,
            'excluded_failure_radius': 0,
            'excluded_analytic': 2560,
            'rejection_counts': {
                'bounds_cell_grid_mass_vol': 2560,
                'speed': 0,
                'l1c_inlet_re': 0,
                'l1a_air_df': 0,
                'l1b_rounded': 0,
            },
            'replaced_feasible': 0,
            'rounds_used': 1,
            'rounds': [{
                'round': 1,
                'generated': 2560,
                'excluded_dedupe': 0,
                'excluded_failure_radius': 0,
                'excluded_analytic': 2560,
                'rejection_counts': {
                    'bounds_cell_grid_mass_vol': 2560,
                    'speed': 0,
                    'l1c_inlet_re': 0,
                    'l1a_air_df': 0,
                    'l1b_rounded': 0,
                },
                'surviving': 0,
            }],
            'has_feasible_anchors': True,
            'exclusion_ratio': 1.0,
        }
    doc['analytic_prescreen']['iterations'] = [it1, fake_it2]
    init_p = doc['analytic_prescreen']['initial']
    tot_t = init_p['seed_tested'] + init_p['sobol_tested'] + it1['pool_total'] + fake_it2['pool_total']
    tot_e = (
        init_p['seed_excluded_analytic']
        + init_p['sobol_excluded_analytic']
        + it1['excluded_analytic']
        + fake_it2['excluded_analytic']
    )
    doc['analytic_prescreen']['total_tested'] = tot_t
    doc['analytic_prescreen']['total_excluded_analytic'] = tot_e
    doc['analytic_prescreen']['analytic_exclusion_ratio'] = tot_e / tot_t
    doc['analytic_prescreen']['rejection_counts'] = {
        s: int(init_p['rejection_counts'][s]) + int(it1['rejection_counts'][s]) + int(fake_it2['rejection_counts'][s])
        for s in init_p['rejection_counts']
    }
    pfc.apply_parametric_recommendations(doc)
    (fake_ex_dir / 'optimization.json').write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
    before_bytes = (fake_ex_dir / 'optimization.json').read_bytes()

    # Must be rejected by strict audit (both completed and allow_incomplete_study=True), scalar validator, publish, export.
    with pytest.raises(pfc.FineCheckEvidenceError, match='full budget|full expansion'):
        pfc.audit_fine_check_evidence(fake_ex_dir, doc, strict=True, allow_incomplete_study=False)
    with pytest.raises(pfc.FineCheckEvidenceError, match='full budget|full expansion'):
        pfc.audit_fine_check_evidence(fake_ex_dir, doc, strict=True, allow_incomplete_study=True)
    with pytest.raises(ValueError, match='full budget|full expansion'):
        opt.validate_completed_parametric_archive(fake_ex_dir)
    with pytest.raises(pfc.FineCheckEvidenceError):
        pfc.verify_parametric_design(fake_ex_dir, 0, workers=1)
    assert (fake_ex_dir / 'optimization.json').read_bytes() == before_bytes
    with pytest.raises(pfc.FineCheckEvidenceError):
        export_pareto_data(doc, tmp_path / f'r2_h2_fake_{method_name}.csv', study_dir=fake_ex_dir)

    # Also test paused-in-fine-check resume rejects BEFORE copying to destination directory!
    paused_doc = deepcopy(doc)
    paused_doc['status'] = 'paused'
    paused_doc['stage'] = 'fine_check'
    (fake_ex_dir / 'optimization.json').write_text(json.dumps(paused_doc, indent=2) + '\n', encoding='utf-8')
    resumed_dst = tmp_path / f'r2_h2_dst_{method_name}'
    with pytest.raises(ValueError, match='full budget|full expansion'):
        opt.resume_parametric_optimization(fake_ex_dir / 'optimization.json', output_dir=resumed_dst, workers=1)
    assert not resumed_dst.exists()

    # 2. Stage rejection_counts.speed += 1 drift is rejected uniformly by strict audit, scalar validator, publish, and export.
    stage_dir = tmp_path / f'r2_h2_stage_{method_name}'
    shutil.copytree(base_dir, stage_dir)
    sdoc = json.loads((stage_dir / 'optimization.json').read_text(encoding='utf-8'))
    sdoc['analytic_prescreen']['rejection_counts']['speed'] = int(sdoc['analytic_prescreen']['rejection_counts']['speed']) + 1
    (stage_dir / 'optimization.json').write_text(json.dumps(sdoc, indent=2) + '\n', encoding='utf-8')
    s_before = (stage_dir / 'optimization.json').read_bytes()
    with pytest.raises(pfc.FineCheckEvidenceError, match='rejection_counts'):
        pfc.audit_fine_check_evidence(stage_dir, sdoc, strict=True)
    with pytest.raises(ValueError, match='rejection_counts'):
        opt.validate_completed_parametric_archive(stage_dir)
    with pytest.raises(pfc.FineCheckEvidenceError, match='rejection_counts'):
        pfc.verify_parametric_design(stage_dir, 0, workers=1)
    assert (stage_dir / 'optimization.json').read_bytes() == s_before
    with pytest.raises(pfc.FineCheckEvidenceError, match='rejection_counts'):
        export_pareto_data(sdoc, tmp_path / f'r2_h2_stage_{method_name}.csv', study_dir=stage_dir)


def test_hardening_r2_h3_failed_coarse_designs_claim_fields_rejected(tmp_path, monkeypatch):
    """Hardening r2 High 3: Missing claim_fields on completed sibling or qualification-failed coarse designs blocks audit, publish, scalar, and export."""
    import shutil

    # Case 1: 2-condition study where design 1 fails with completed C1 + genuine physical water_state failure C2.
    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds2 = [('C1', cfg, 0.877528, 1.211560), ('C2', cfg, 0.920000, 1.280000)]
    limits2 = {
        'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0},
        'C2': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0},
    }

    def _two_cond_handler(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        res = _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy=pol,
        )
        if idx == 1:
            bp = Path(output_dir) / 'batch.json'
            bdoc = json.loads(bp.read_text(encoding='utf-8'))
            bdoc['status'] = 'failed'
            bdoc['reason'] = 'One or more conditions failed; no aggregate objectives'
            bdoc['conditions'][1] = {
                'condition_id': 'C2',
                'status': 'failed',
                'stage': 'solve',
                'failure_kind': 'water_state',
                'reason': 'WaterStateError: water boiled',
                'eligibility': None,
                'qualification': None,
                'acceptance': None,
                'claims': None,
                'metrics_file': None,
                'result_file': None,
                'case_file': None,
                'water_subcooling_margin': {'A': None, 'B': None},
            }
            bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
            return {
                'status': 'failed',
                'reason': bdoc['reason'],
                'conditions': bdoc['conditions'],
                'summaries': {},
            }
        return res

    dir2 = tmp_path / 'r2_h3_two_cond'
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _two_cond_handler)
    rep2 = opt.run_parametric_optimization(
        conds2,
        output_dir=dir2,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits2},
        port_template='full_open',
        arrangement='cross',
        method='sobol',
        n_init=2,
        n_iter=0,
        q_batch=1,
        seed=9,
        workers=1,
    )
    assert rep2['history'][1]['status'] == 'failed'
    pfc.audit_fine_check_evidence(dir2, rep2, strict=True)
    assert opt.validate_completed_parametric_archive(dir2)['status'] == 'completed'

    for tamper_name in ('drop_strict_passed', 'drop_req_metrics'):
        bad_dir = tmp_path / f'r2_h3_two_cond_{tamper_name}'
        shutil.copytree(dir2, bad_dir)
        bp = bad_dir / 'design_0001' / 'batch.json'
        bdoc = json.loads(bp.read_text(encoding='utf-8'))
        if tamper_name == 'drop_strict_passed':
            bdoc['conditions'][0]['acceptance'].pop('strict_passed')
        else:
            bdoc['conditions'][0]['qualification']['design']['requirements'].pop('metrics')
        bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
        before_opt = (bad_dir / 'optimization.json').read_bytes()
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.audit_fine_check_evidence(bad_dir, rep2, strict=True)
        with pytest.raises(ValueError):
            opt.validate_completed_parametric_archive(bad_dir)
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.verify_parametric_design(bad_dir, 0, workers=1)
        assert (bad_dir / 'optimization.json').read_bytes() == before_opt
        with pytest.raises(pfc.FineCheckEvidenceError):
            export_pareto_data(rep2, tmp_path / f'r2_h3_2c_{tamper_name}.csv', study_dir=bad_dir)

    # Case 2: 1-condition study where design 1 fails qualification/applicability with populated qualification & acceptance.
    conds1 = [('C1', cfg, 0.877528, 1.211560)]
    limits1 = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}

    def _one_cond_handler(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        if idx == 1:
            return _write_fake_batch(
                Path(output_dir), conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
                formal=False,
                exploration=False,
                fail_stage='qualification',
                fail_kind='applicability',
                policy=pol,
            )
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy=pol,
        )

    dir1 = tmp_path / 'r2_h3_one_cond'
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _one_cond_handler)
    rep1 = opt.run_parametric_optimization(
        conds1,
        output_dir=dir1,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits1},
        port_template='full_open',
        arrangement='cross',
        method='sobol',
        n_init=2,
        n_iter=0,
        q_batch=1,
        seed=9,
        workers=1,
    )
    assert rep1['history'][1]['status'] == 'failed'
    pfc.audit_fine_check_evidence(dir1, rep1, strict=True)
    assert opt.validate_completed_parametric_archive(dir1)['status'] == 'completed'

    for tamper_name in ('drop_strict_passed', 'drop_req_metrics'):
        bad_dir = tmp_path / f'r2_h3_one_cond_{tamper_name}'
        shutil.copytree(dir1, bad_dir)
        bp = bad_dir / 'design_0001' / 'batch.json'
        bdoc = json.loads(bp.read_text(encoding='utf-8'))
        if tamper_name == 'drop_strict_passed':
            bdoc['conditions'][0]['acceptance'].pop('strict_passed')
        else:
            bdoc['conditions'][0]['qualification']['design']['requirements'].pop('metrics')
        bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
        before_opt = (bad_dir / 'optimization.json').read_bytes()
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.audit_fine_check_evidence(bad_dir, rep1, strict=True)
        with pytest.raises(ValueError):
            opt.validate_completed_parametric_archive(bad_dir)
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.verify_parametric_design(bad_dir, 0, workers=1)
        assert (bad_dir / 'optimization.json').read_bytes() == before_opt
        with pytest.raises(pfc.FineCheckEvidenceError):
            export_pareto_data(rep1, tmp_path / f'r2_h3_1c_{tamper_name}.csv', study_dir=bad_dir)


def test_hardening_r2_h4_bidirectional_exception_detail_linkage(tmp_path, monkeypatch):
    """Hardening r2 High 4: Bidirectional linkage between outside_checks, extrapolation_checks, and claims.ranges rejects all tampered variants."""
    import shutil

    # 1. Clean JSON-roundtripped low-Re study + valid independent df_speed_admission control.
    study_dir = tmp_path / 'r2_h4_base'
    _build_synthetic_study(
        study_dir,
        n_designs=1,
        coarse_specs={0: {'formal': False, 'exploration': True, 'low_re_share': {'A': 0.0, 'B': 0.08}}},
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
        monkeypatch=monkeypatch,
    )
    rep = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
    pfc.audit_fine_check_evidence(study_dir, rep, strict=True)
    assert opt.validate_completed_parametric_archive(study_dir)['status'] == 'completed'

    # Valid independent df_speed_admission entry passes alongside admitted low-Re entry.
    ctrl_row = json.loads((study_dir / 'design_0000' / 'batch.json').read_text(encoding='utf-8'))['conditions'][0]
    speed_chk = {
        'group': 'inlet',
        'side': 'A',
        'source': ['df-experimental', 'air', 'Gyroid'],
        'quantity': 'inlet u',
        'unit': 'm/s',
        'status': 'outside_limit',
        'bounds': [1.0, 12.0],
        'allowed_bounds': [0.9, 13.2],
        'minimum': [14.0, [0, 0, 0]],
        'maximum': [14.0, [0, 0, 0]],
    }
    ctrl_row['acceptance']['df_speed_admission'] = {
        'passed': True,
        'admitted_checks': [json.loads(json.dumps(speed_chk))],
    }
    ctrl_row['acceptance']['extrapolation_checks'].append(json.loads(json.dumps(speed_chk)))
    ctrl_row['eligibility']['exceptions_used'] = ['low_re_corners', 'df_speed_admission']
    ctrl_policy = {
        'allow_nu_re_extrapolation': False,
        'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0,
        'allow_df_speed_admission': True,
        'allow_calibration_transfer': False,
    }
    pfc._recompute_condition_eligibility(ctrl_row, 'r2_h4_df_speed_control', policy=ctrl_policy)

    # 2. Every independent mutation on JSON-roundtripped batch.json is rejected by audit, publish, scalar validator, and export.
    mutations = [
        'no_ec',
        'omit_one',
        'wrong_quantity',
        'wrong_source',
        'wrong_unit',
        'mixed_high_re_wrong_qty',
        'wrong_flag',
        'omitted_observed_max',
    ]
    for mut in mutations:
        mut_dir = tmp_path / f'r2_h4_{mut}'
        shutil.copytree(study_dir, mut_dir)
        bp = mut_dir / 'design_0000' / 'batch.json'
        bdoc = json.loads(bp.read_text(encoding='utf-8'))
        c0 = bdoc['conditions'][0]
        if mut == 'no_ec':
            c0['acceptance']['extrapolation_checks'] = []
        elif mut == 'omit_one':
            # Add a second outside_check + claims range while leaving extrapolation_checks with only one.
            extra_oc = json.loads(json.dumps(c0['acceptance']['low_re_corners']['outside_checks'][0]))
            extra_oc['source'] = ['nu', extra_oc['source'][1], extra_oc['source'][2]]
            c0['acceptance']['low_re_corners']['outside_checks'].append(extra_oc)
            extra_rng = json.loads(json.dumps(c0['claims']['ranges'][0]))
            extra_rng['source'] = ['nu', extra_rng['source'][1], extra_rng['source'][2]]
            c0['claims']['ranges'].append(extra_rng)
        elif mut == 'wrong_quantity':
            c0['acceptance']['extrapolation_checks'][0]['quantity'] = 'pressure'
        elif mut == 'wrong_source':
            c0['acceptance']['extrapolation_checks'][0]['source'] = ['bogus', 'air', 'Gyroid']
        elif mut == 'wrong_unit':
            c0['acceptance']['extrapolation_checks'][0]['unit'] = 'Pa'
        elif mut == 'mixed_high_re_wrong_qty':
            c0['acceptance']['extrapolation_checks'][0]['quantity'] = 'pressure'
            c0['acceptance']['extrapolation_checks'][0]['maximum'] = [16500.0, [0, 0, 0]]
        elif mut == 'wrong_flag':
            c0['acceptance']['nu_re_extrapolated'] = False
        elif mut == 'omitted_observed_max':
            c0['claims']['ranges'][0].pop('observed_max')
        bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
        before_opt = (mut_dir / 'optimization.json').read_bytes()

        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.audit_fine_check_evidence(mut_dir, rep, strict=True)
        with pytest.raises(ValueError):
            opt.validate_completed_parametric_archive(mut_dir)
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.verify_parametric_design(mut_dir, 0, workers=1)
        assert (mut_dir / 'optimization.json').read_bytes() == before_opt
        with pytest.raises(pfc.FineCheckEvidenceError):
            export_pareto_data(rep, tmp_path / f'r2_h4_{mut}.csv', study_dir=mut_dir)


@pytest.mark.parametrize('method_name', ['sobol', 'qlognehvi'])
def test_hardening_r3_h1_repause_during_exhausted_resume_reopens_and_finishes(tmp_path, monkeypatch, method_name):
    """Hardening r3 H1: Repausing on first check during resume after legal exhaustion keeps a reopenable checkpoint."""
    if method_name == 'qlognehvi':
        pytest.importorskip('botorch')
    from tm1.applications.optimization.parametric_space import ParametricSpace
    from tm1.run_control.paused_run import PausedRun

    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}
    real_screen = ParametricSpace.screen_candidates_with_stats
    eval_count = {'n': 0}

    def _exhaust_after_3(self, x_mat, **kw):
        if eval_count['n'] >= 3:
            n_rows = int(np.asarray(x_mat).shape[0])
            return np.zeros(n_rows, dtype=bool), {
                'rejection_counts': {
                    'bounds_cell_grid_mass_vol': n_rows,
                    'speed': 0,
                    'l1c_inlet_re': 0,
                    'l1a_air_df': 0,
                    'l1b_rounded': 0,
                },
                'stage_codes': np.ones(n_rows, dtype=np.int8),
                'scalar_fallback_count': 0,
                'n_total': n_rows,
            }
        return real_screen(self, x_mat, **kw)

    def _coarse_eval(conditions, *, output_dir, **kwargs):
        eval_count['n'] += 1
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy=pol,
        )

    def _fine_pause(conditions, *, output_dir, **kwargs):
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy=pol,
        )
        raise PausedRun(Path(output_dir) / 'batch.json')

    def _fine_ok(conditions, *, output_dir, **kwargs):
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy=pol,
        )

    src_dir = tmp_path / f'r3_h1_src_{method_name}'
    repause_dir = tmp_path / f'r3_h1_repause_{method_name}'
    done_dir = tmp_path / f'r3_h1_done_{method_name}'
    direct_dir = tmp_path / f'r3_h1_direct_{method_name}'
    monkeypatch.setattr(ParametricSpace, 'screen_candidates_with_stats', _exhaust_after_3)
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _coarse_eval)
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fine_pause)

    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=src_dir,
            variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            port_template='full_open',
            arrangement='cross',
            method=method_name,
            n_init=2,
            n_iter=2,
            q_batch=1,
            seed=7,
            workers=1,
            fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0},
        )

    # First resume hits pause_check=True immediately before fine_check runs.
    eval_count['n'] = 0
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fine_ok)
    with pytest.raises(PausedRun):
        opt.resume_parametric_optimization(
            src_dir / 'optimization.json', output_dir=repause_dir, workers=1, pause_check=lambda: True,
        )
    rp_doc = read_record(repause_dir / 'optimization.json')['body']
    assert rp_doc['status'] == 'paused'
    assert rp_doc['stage'] == 'fine_check'
    assert rp_doc['stop_reason'] == 'candidate_pool_exhausted'
    assert rp_doc['iteration'] == 2
    assert [it['iteration'] for it in rp_doc['analytic_prescreen']['iterations']] == [1, 2]
    pfc.audit_fine_check_evidence(repause_dir, rp_doc, strict=True, allow_incomplete_study=True)

    # Second resume from the repaused checkpoint finishes identically to single-shot resume.
    eval_count['n'] = 0
    done = opt.resume_parametric_optimization(repause_dir / 'optimization.json', output_dir=done_dir, workers=1)
    eval_count['n'] = 0
    direct = opt.resume_parametric_optimization(src_dir / 'optimization.json', output_dir=direct_dir, workers=1)
    eval_count['n'] = 0
    assert done['status'] == 'completed'
    assert done['stop_reason'] == 'candidate_pool_exhausted'
    assert done['iteration'] == 2
    assert [it['iteration'] for it in done['analytic_prescreen']['iterations']] == [1, 2]
    assert done['recommended_indices'] == direct['recommended_indices']
    assert done['coarse_pareto_indices'] == direct['coarse_pareto_indices']
    assert done['recommendation_revision'] == direct['recommendation_revision'] == 1
    pfc.audit_fine_check_evidence(done_dir, done, strict=True)
    assert opt.validate_completed_parametric_archive(done_dir)['status'] == 'completed'
    assert read_record(done_dir / 'optimization.json')['body']['status'] == 'completed'
    assert export_pareto_data(done, tmp_path / f'r3_h1_{method_name}.csv', study_dir=done_dir)['n_recommended'] == 1


def test_hardening_r3_h2_one_ulp_legal_margin_boundary_production_evidence(tmp_path, monkeypatch):
    """Hardening r3 H2: Production 1-ULP margin boundary passes read_record, scalar, resume, and strict audit."""
    import math
    import shutil
    from tm1.run_control.paused_run import PausedRun

    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}

    b_exact = 360.0
    b_1ulp_in = math.nextafter(360.0, -math.inf)
    b_2ulp_out = math.nextafter(b_1ulp_in, -math.inf)

    for tag, re_b0, exp_status in (
        ('exact_360', b_exact, 'within_margin'),
        ('one_ulp_in', b_1ulp_in, 'within_margin'),
        ('two_ulp_out', b_2ulp_out, 'outside_limit'),
    ):
        cond_row, qual, claims, acc, passed = _build_prod_applicability_evidence(
            500.0, re_b0, fluid_a='air', fluid_b='air', re_a_rest=800.0, re_b_rest=800.0, corner_limit=1.0,
        )
        elig = cond_row['eligibility']
        assert passed is True
        nu_b_rows = [
            r for r in claims['ranges']
            if r.get('group') == 'final' and r.get('side') == 'B' and r.get('quantity') == 'Re'
        ]
        assert nu_b_rows and all(r['status'] == exp_status for r in nu_b_rows)

        sdir = tmp_path / f'r3_h2_{tag}'

        def _handler(conditions, *, output_dir, **kwargs):
            pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
            res = _write_fake_batch(
                Path(output_dir), conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
                formal=False,
                exploration=True,
                policy=pol,
            )
            bp = Path(output_dir) / 'batch.json'
            bdoc = json.loads(bp.read_text(encoding='utf-8'))
            c0 = bdoc['conditions'][0]
            q_copy = deepcopy(qual)
            q_copy['source_result_id'] = c0['qualification']['source_result_id']
            q_copy['physical'] = deepcopy(c0['qualification']['physical'])
            c0['qualification'] = q_copy
            c0['claims'] = deepcopy(claims)
            c0['acceptance'] = deepcopy(acc)
            c0['eligibility'] = deepcopy(elig)
            c0['drag_sources'] = deepcopy(cond_row['drag_sources'])
            c0['df_application'] = deepcopy(cond_row['df_application'])
            c0['df_metadata'] = deepcopy(cond_row['df_metadata'])
            bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
            mp = Path(output_dir) / c0['metrics_file']
            mdoc = json.loads(mp.read_text(encoding='utf-8'))
            mdoc['qualification'] = q_copy
            mp.write_text(json.dumps(mdoc, indent=2) + '\n', encoding='utf-8')
            res['conditions'][0]['eligibility'] = deepcopy(elig)
            res['conditions'][0]['drag_sources'] = deepcopy(cond_row['drag_sources'])
            res['summaries']['C1']['eligibility'] = deepcopy(elig)
            res['summaries']['C1']['acceptance'] = deepcopy(acc)
            return res

        monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _handler)
        rep = opt.run_parametric_optimization(
            conds,
            output_dir=sdir,
            variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            port_template='full_open',
            arrangement='cross',
            method='sobol',
            n_init=1,
            n_iter=0,
            q_batch=1,
            seed=3,
            workers=1,
            allow_low_re_corners=True,
            max_low_re_heat_share=1.0,
        )
        pfc.audit_fine_check_evidence(sdir, rep, strict=True)
        assert opt.validate_completed_parametric_archive(sdir)['status'] == 'completed'
        assert read_record(sdir / 'optimization.json')['body']['status'] == 'completed'

        # Paused resume copy succeeds up to immediate pause_check.
        pdir = tmp_path / f'r3_h2_paused_{tag}'
        rdir = tmp_path / f'r3_h2_resumed_{tag}'
        shutil.copytree(sdir, pdir)
        pdoc = json.loads((pdir / 'optimization.json').read_text(encoding='utf-8'))
        pdoc['status'] = 'paused'
        pdoc['stage'] = 'initial'
        (pdir / 'optimization.json').write_text(json.dumps(pdoc, indent=2) + '\n', encoding='utf-8')
        with pytest.raises(PausedRun):
            opt.resume_parametric_optimization(
                pdir / 'optimization.json', output_dir=rdir, workers=1, pause_check=lambda: True,
            )
        assert (rdir / 'optimization.json').is_file()

        # Negative control on 2-ULP-below value: forging status='within_margin' MUST still reject!
        if tag == 'two_ulp_out':
            bad_dir = tmp_path / 'r3_h2_bad_2ulp'
            shutil.copytree(sdir, bad_dir)
            bp = bad_dir / 'design_0000' / 'batch.json'
            bdoc = json.loads(bp.read_text(encoding='utf-8'))
            for rng in bdoc['conditions'][0]['claims']['ranges']:
                if rng.get('group') == 'final' and rng.get('side') == 'B' and rng.get('quantity') == 'Re':
                    rng['status'] = 'within_margin'
            bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
            with pytest.raises(pfc.FineCheckEvidenceError, match='below allowed_min'):
                pfc.audit_fine_check_evidence(bad_dir, rep, strict=True)
            with pytest.raises(ValueError, match='below allowed_min'):
                opt.validate_completed_parametric_archive(bad_dir)


def test_hardening_r3_h3_bo_failure_radius_requires_prior_failed_history(tmp_path, monkeypatch):
    """Hardening r3 H3: BO excluded_failure_radius > 0 requires a prior failed design in prefix history."""
    import shutil
    pytest.importorskip('botorch')

    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}

    def _ok_coarse(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {
                'Q_hot': 60000.0 + idx * 1500.0,
                'Q_cold': 60000.0 + idx * 1500.0,
                'dP_A': 12000.0 + idx * 500.0,
                'dP_B': 8000.0,
            },
            formal=True,
            policy=pol,
        )

    base_dir = tmp_path / 'r3_h3_base'
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _ok_coarse)
    opt.run_parametric_optimization(
        conds,
        output_dir=base_dir,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open',
        arrangement='cross',
        method='qlognehvi',
        n_init=2,
        n_iter=2,
        q_batch=1,
        seed=11,
        workers=1,
    )

    # 1. Zero-failure history with full 3-round (2560/9216/18432 = 30208) exhaustion attributed to failure_radius -> REJECT.
    zero_rc = {s: 0 for s in ('bounds_cell_grid_mass_vol', 'speed', 'l1c_inlet_re', 'l1a_air_df', 'l1b_rounded')}
    rad_dir = tmp_path / 'r3_h3_fake_radius'
    shutil.copytree(base_dir, rad_dir)
    doc = json.loads((rad_dir / 'optimization.json').read_text(encoding='utf-8'))
    doc['history'] = doc['history'][:3]
    doc['proposals'] = doc['proposals'][:1]
    doc['n_evaluated'] = doc['n_usable'] = doc['n_coarse_formal'] = 3
    doc['n_feasible'] = sum(int(r['feasible']) for r in doc['history'])
    doc['n_failed'] = 0
    doc['usable_fraction'] = 1.0
    doc['stop_reason'] = 'candidate_pool_exhausted'
    doc['iteration'] = 2
    it1 = deepcopy(doc['analytic_prescreen']['iterations'][0])
    fake_it2 = {
        'iteration': 2,
        'pool_total': 30208,
        'pool_feasible': 0,
        'excluded_dedupe': 0,
        'excluded_failure_radius': 30208,
        'excluded_analytic': 0,
        'rejection_counts': dict(zero_rc),
        'replaced_feasible': 0,
        'rounds_used': 3,
        'rounds': [
            {
                'round': r_idx,
                'generated': gen,
                'excluded_dedupe': 0,
                'excluded_failure_radius': gen,
                'excluded_analytic': 0,
                'rejection_counts': dict(zero_rc),
                'surviving': 0,
            }
            for r_idx, gen in enumerate((2560, 9216, 18432), 1)
        ],
        'has_feasible_anchors': True,
        'exclusion_ratio': 0.0,
    }
    doc['analytic_prescreen']['iterations'] = [it1, fake_it2]
    init_p = doc['analytic_prescreen']['initial']
    tot_t = init_p['seed_tested'] + init_p['sobol_tested'] + it1['pool_total'] + 30208
    tot_e = init_p['seed_excluded_analytic'] + init_p['sobol_excluded_analytic'] + it1['excluded_analytic']
    doc['analytic_prescreen']['total_tested'] = tot_t
    doc['analytic_prescreen']['total_excluded_analytic'] = tot_e
    doc['analytic_prescreen']['analytic_exclusion_ratio'] = tot_e / tot_t
    doc['analytic_prescreen']['rejection_counts'] = {
        s: int(init_p['rejection_counts'][s]) + int(it1['rejection_counts'][s])
        for s in init_p['rejection_counts']
    }
    pfc.apply_parametric_recommendations(doc)
    (rad_dir / 'optimization.json').write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
    before_bytes = (rad_dir / 'optimization.json').read_bytes()

    with pytest.raises(pfc.FineCheckEvidenceError, match='excluded_failure_radius'):
        pfc.audit_fine_check_evidence(rad_dir, doc, strict=True)
    with pytest.raises(ValueError, match='excluded_failure_radius'):
        opt.validate_completed_parametric_archive(rad_dir)
    with pytest.raises(pfc.FineCheckEvidenceError, match='excluded_failure_radius'):
        pfc.verify_parametric_design(rad_dir, 0, workers=1)
    assert (rad_dir / 'optimization.json').read_bytes() == before_bytes
    with pytest.raises(pfc.FineCheckEvidenceError, match='excluded_failure_radius'):
        export_pareto_data(doc, tmp_path / 'r3_h3_rad.csv', study_dir=rad_dir)

    paused_rad = deepcopy(doc)
    paused_rad['status'] = 'paused'
    paused_rad['stage'] = 'fine_check'
    (rad_dir / 'optimization.json').write_text(json.dumps(paused_rad, indent=2) + '\n', encoding='utf-8')
    dst_rad = tmp_path / 'r3_h3_rad_dst'
    with pytest.raises(ValueError, match='excluded_failure_radius'):
        opt.resume_parametric_optimization(rad_dir / 'optimization.json', output_dir=dst_rad, workers=1)
    assert not dst_rad.exists()

    # 2. Failure appearing ONLY after iteration 1 still rejects excluded_failure_radius > 0 on iteration 1.
    later_fail_doc = deepcopy(json.loads((base_dir / 'optimization.json').read_text(encoding='utf-8')))
    later_fail_doc['history'][2]['status'] = 'failed'
    it0 = later_fail_doc['analytic_prescreen']['iterations'][0]
    it0['excluded_failure_radius'] = 1
    it0['pool_feasible'] = int(it0['pool_feasible']) - 1
    it0['rounds'][-1]['excluded_failure_radius'] = 1
    it0['rounds'][-1]['surviving'] = int(it0['rounds'][-1]['surviving']) - 1
    errs_later = pfc.validate_analytic_prescreen_record(
        later_fail_doc, method='qlognehvi', q_batch=1, n_proposals=2, stop_reason=None,
        require_completed_counts=True, allow_pre_4d_archive=False,
        history=later_fail_doc['history'], n_init=2,
    )
    assert any('excluded_failure_radius' in e for e in errs_later)

    # 3. Positive control: when a real failed design exists in prefix history, excluded_failure_radius > 0 is accepted.
    prior_fail_doc = deepcopy(json.loads((base_dir / 'optimization.json').read_text(encoding='utf-8')))
    prior_fail_doc['history'][0]['status'] = 'failed'
    it0_ok = prior_fail_doc['analytic_prescreen']['iterations'][0]
    it0_ok['excluded_failure_radius'] = 1
    it0_ok['pool_feasible'] = int(it0_ok['pool_feasible']) - 1
    it0_ok['rounds'][-1]['excluded_failure_radius'] = 1
    it0_ok['rounds'][-1]['surviving'] = int(it0_ok['rounds'][-1]['surviving']) - 1
    errs_ok = pfc.validate_analytic_prescreen_record(
        prior_fail_doc, method='qlognehvi', q_batch=1, n_proposals=2, stop_reason=None,
        require_completed_counts=True, allow_pre_4d_archive=False,
        history=prior_fail_doc['history'], n_init=2,
    )
    assert errs_ok == []


def test_hardening_r3_h4_missing_prescreen_and_sobol_rounds_or_excess_feasible(tmp_path, monkeypatch):
    """Hardening r3 H4: Missing/null analytic_prescreen, Sobol non-empty rounds, and Sobol pool_feasible > q_batch reject everywhere."""
    import shutil

    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}

    def _ok_coarse(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {
                'Q_hot': 60000.0 + idx * 1500.0,
                'Q_cold': 60000.0 + idx * 1500.0,
                'dP_A': 12000.0 + idx * 500.0,
                'dP_B': 8000.0,
            },
            formal=True,
            policy=pol,
        )

    base_dir = tmp_path / 'r3_h4_sobol_base'
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _ok_coarse)
    opt.run_parametric_optimization(
        conds,
        output_dir=base_dir,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open',
        arrangement='cross',
        method='sobol',
        n_init=2,
        n_iter=1,
        q_batch=1,
        seed=5,
        workers=1,
    )

    for case_name in ('delete_ps', 'null_ps', 'sobol_bad_rounds', 'sobol_excess_feasible'):
        tdir = tmp_path / f'r3_h4_{case_name}'
        shutil.copytree(base_dir, tdir)
        doc = json.loads((tdir / 'optimization.json').read_text(encoding='utf-8'))
        if case_name == 'delete_ps':
            doc.pop('analytic_prescreen')
        elif case_name == 'null_ps':
            doc['analytic_prescreen'] = None
        elif case_name == 'sobol_bad_rounds':
            doc['analytic_prescreen']['iterations'][0]['rounds'] = [{
                'round': 1,
                'generated': 1,
                'excluded_dedupe': 0,
                'excluded_failure_radius': 0,
                'excluded_analytic': 0,
                'rejection_counts': {s: 0 for s in ('bounds_cell_grid_mass_vol', 'speed', 'l1c_inlet_re', 'l1a_air_df', 'l1b_rounded')},
                'surviving': 201,
            }]
        elif case_name == 'sobol_excess_feasible':
            it0 = doc['analytic_prescreen']['iterations'][0]
            it0['pool_feasible'] = 2
            it0['pool_total'] = int(it0['pool_total']) + 1
            it0['exclusion_ratio'] = float(it0['excluded_analytic'] / it0['pool_total'])
            doc['analytic_prescreen']['total_tested'] = int(doc['analytic_prescreen']['total_tested']) + 1
            doc['analytic_prescreen']['analytic_exclusion_ratio'] = (
                doc['analytic_prescreen']['total_excluded_analytic']
                / doc['analytic_prescreen']['total_tested']
            )
        (tdir / 'optimization.json').write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        before_bytes = (tdir / 'optimization.json').read_bytes()

        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.audit_fine_check_evidence(tdir, doc, strict=True)
        with pytest.raises(ValueError):
            opt.validate_completed_parametric_archive(tdir)
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.verify_parametric_design(tdir, 0, workers=1)
        assert (tdir / 'optimization.json').read_bytes() == before_bytes
        with pytest.raises(pfc.FineCheckEvidenceError):
            export_pareto_data(doc, tmp_path / f'r3_h4_{case_name}.csv', study_dir=tdir)
        with pytest.raises(Exception):
            read_record(tdir / 'optimization.json')


def test_hardening_r3_h5_failed_condition_metrics_qualification_mismatch(tmp_path, monkeypatch):
    """Hardening r3 H5: Tampering metrics.json qualification on a failed coarse design is rejected before publish."""
    import shutil

    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}

    def _handler(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        if idx == 1:
            return _write_fake_batch(
                Path(output_dir), conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
                formal=False,
                exploration=False,
                fail_stage='qualification',
                fail_kind='applicability',
                policy=pol,
            )
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 62000.0, 'Q_cold': 62000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True,
            policy=pol,
        )

    base_dir = tmp_path / 'r3_h5_base'
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _handler)
    rep = opt.run_parametric_optimization(
        conds,
        output_dir=base_dir,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open',
        arrangement='cross',
        method='sobol',
        n_init=2,
        n_iter=0,
        q_batch=1,
        seed=9,
        workers=1,
    )
    pfc.audit_fine_check_evidence(base_dir, rep, strict=True)

    for tamper_name in ('drop_req_metrics', 'flip_exec_passed'):
        bad_dir = tmp_path / f'r3_h5_{tamper_name}'
        shutil.copytree(base_dir, bad_dir)
        mp = bad_dir / 'design_0001' / 'condition_001' / 'run' / 'metrics.json'
        mdoc = json.loads(mp.read_text(encoding='utf-8'))
        if tamper_name == 'drop_req_metrics':
            mdoc['qualification']['design']['requirements'].pop('metrics')
        else:
            mdoc['qualification']['execution']['passed'] = False
        mp.write_text(json.dumps(mdoc, indent=2) + '\n', encoding='utf-8')
        before_opt = (bad_dir / 'optimization.json').read_bytes()

        with pytest.raises(pfc.FineCheckEvidenceError, match='qualification disagrees'):
            pfc.audit_fine_check_evidence(bad_dir, rep, strict=True)
        with pytest.raises(pfc.FineCheckEvidenceError, match='qualification disagrees'):
            pfc.verify_parametric_design(bad_dir, 0, workers=1)
        assert (bad_dir / 'optimization.json').read_bytes() == before_opt
        with pytest.raises(pfc.FineCheckEvidenceError, match='qualification disagrees'):
            export_pareto_data(rep, tmp_path / f'r3_h5_{tamper_name}.csv', study_dir=bad_dir)
        with pytest.raises(Exception):
            read_record(bad_dir / 'optimization.json')


def test_hardening_r4_h1_exhaustion_preconditions_bo_init_and_k_fail_stop(tmp_path, monkeypatch):
    """Hardening r4 H1: Forged exhaustion cannot bypass BO 2-usable-init threshold or K_fail_stop; Sobol 1-usable still passes."""
    import shutil
    from tm1.applications.optimization.parametric_space import ParametricSpace

    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}
    zero_rc = {s: 0 for s in ('bounds_cell_grid_mass_vol', 'speed', 'l1c_inlet_re', 'l1a_air_df', 'l1b_rounded')}
    real_screen = ParametricSpace.screen_candidates_with_stats

    # 1. Sobol 6-init with 1 completed + 5 consecutive failures hits K_fail_stop=5; forging exhaustion MUST reject everywhere.
    def _one_ok_five_fail(conditions, *, output_dir, **kwargs):
        idx = int(Path(output_dir).name.removeprefix('design_'))
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        if idx == 0:
            return _write_fake_batch(
                Path(output_dir), conditions,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
                formal=True, policy=pol,
            )
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=False, exploration=False, fail_stage='qualification', fail_kind='applicability', policy=pol,
        )

    kstop_dir = tmp_path / 'r4_h1_kstop'
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _one_ok_five_fail)
    krep = opt.run_parametric_optimization(
        conds, output_dir=kstop_dir, variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open', arrangement='cross', method='sobol',
        n_init=6, n_iter=2, q_batch=1, seed=11, workers=1,
    )
    assert krep['stop_reason'] == 'consecutive_non_analytic_failures'

    forged_k_dir = tmp_path / 'r4_h1_kstop_forged'
    shutil.copytree(kstop_dir, forged_k_dir)
    kdoc = json.loads((forged_k_dir / 'optimization.json').read_text(encoding='utf-8'))
    kdoc['stop_reason'] = 'candidate_pool_exhausted'
    kdoc['iteration'] = 1
    rc_16384 = {**zero_rc, 'bounds_cell_grid_mass_vol': 16384}
    kdoc['analytic_prescreen']['iterations'] = [{
        'iteration': 1, 'pool_total': 16384, 'pool_feasible': 0,
        'excluded_dedupe': 0, 'excluded_failure_radius': 0, 'excluded_analytic': 16384,
        'rejection_counts': rc_16384, 'rounds_used': 1, 'exclusion_ratio': 1.0,
        'prescreen_elapsed_s': 0.0, 'fit_elapsed_s': 0.0, 'acq_elapsed_s': 0.0,
    }]
    init_p = kdoc['analytic_prescreen']['initial']
    tot_t = init_p['seed_tested'] + init_p['sobol_tested'] + 16384
    tot_e = init_p['seed_excluded_analytic'] + init_p['sobol_excluded_analytic'] + 16384
    kdoc['analytic_prescreen']['total_tested'] = tot_t
    kdoc['analytic_prescreen']['total_excluded_analytic'] = tot_e
    kdoc['analytic_prescreen']['analytic_exclusion_ratio'] = tot_e / tot_t
    kdoc['analytic_prescreen']['rejection_counts'] = {
        s: int(init_p['rejection_counts'][s]) + int(rc_16384[s]) for s in init_p['rejection_counts']
    }
    pfc.apply_parametric_recommendations(kdoc)
    (forged_k_dir / 'optimization.json').write_text(json.dumps(kdoc, indent=2) + '\n', encoding='utf-8')
    k_before = (forged_k_dir / 'optimization.json').read_bytes()

    with pytest.raises(pfc.FineCheckEvidenceError, match='K_fail_stop'):
        pfc.audit_fine_check_evidence(forged_k_dir, kdoc, strict=True)
    with pytest.raises(ValueError, match='K_fail_stop'):
        opt.validate_completed_parametric_archive(forged_k_dir)
    with pytest.raises(pfc.FineCheckEvidenceError, match='K_fail_stop'):
        pfc.verify_parametric_design(forged_k_dir, 0, workers=1)
    assert (forged_k_dir / 'optimization.json').read_bytes() == k_before
    with pytest.raises(pfc.FineCheckEvidenceError, match='K_fail_stop'):
        export_pareto_data(kdoc, tmp_path / 'r4_h1_kstop.csv', study_dir=forged_k_dir)
    with pytest.raises(Exception):
        read_record(forged_k_dir / 'optimization.json')
    k_paused = deepcopy(kdoc)
    k_paused['status'] = 'paused'
    k_paused['stage'] = 'fine_check'
    (forged_k_dir / 'optimization.json').write_text(json.dumps(k_paused, indent=2) + '\n', encoding='utf-8')
    k_dst = tmp_path / 'r4_h1_kstop_dst'
    with pytest.raises(ValueError, match='K_fail_stop'):
        opt.resume_parametric_optimization(forged_k_dir / 'optimization.json', output_dir=k_dst, workers=1)
    assert not k_dst.exists()

    # 2. Legal control: Sobol with 2 init (1 completed + 1 failed, below K=5) legally exhausts and passes all entry points.
    eval_n = {'n': 0}

    def _sobol_1ok_1fail(conditions, *, output_dir, **kwargs):
        eval_n['n'] += 1
        return _one_ok_five_fail(conditions, output_dir=output_dir, **kwargs)

    def _exhaust_after_2(self, x_mat, **kw):
        if eval_n['n'] >= 2:
            n_rows = int(np.asarray(x_mat).shape[0])
            return np.zeros(n_rows, dtype=bool), {
                'rejection_counts': {**zero_rc, 'bounds_cell_grid_mass_vol': n_rows},
                'stage_codes': np.ones(n_rows, dtype=np.int8),
                'scalar_fallback_count': 0,
                'n_total': n_rows,
            }
        return real_screen(self, x_mat, **kw)

    sobol_1ok_dir = tmp_path / 'r4_h1_sobol_1ok_legal'
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _sobol_1ok_1fail)
    monkeypatch.setattr(ParametricSpace, 'screen_candidates_with_stats', _exhaust_after_2)
    srep = opt.run_parametric_optimization(
        conds, output_dir=sobol_1ok_dir, variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open', arrangement='cross', method='sobol',
        n_init=2, n_iter=2, q_batch=1, seed=11, workers=1,
    )
    assert srep['status'] == 'completed'
    assert srep['stop_reason'] == 'candidate_pool_exhausted'
    eval_n['n'] = 0
    pfc.audit_fine_check_evidence(sobol_1ok_dir, srep, strict=True)
    assert opt.validate_completed_parametric_archive(sobol_1ok_dir)['status'] == 'completed'
    assert read_record(sobol_1ok_dir / 'optimization.json')['body']['status'] == 'completed'

    # 3. BO (qlognehvi) with 2 init (1 completed + 1 failed) stops insufficient_usable_initial_designs; forged exhaustion MUST reject.
    monkeypatch.setattr(ParametricSpace, 'screen_candidates_with_stats', real_screen)
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _one_ok_five_fail)
    try:
        import botorch  # noqa: F401
        has_bo = True
    except ImportError:
        has_bo = False
    if has_bo:
        bo_dir = tmp_path / 'r4_h1_bo_1usable'
        brep = opt.run_parametric_optimization(
            conds, output_dir=bo_dir, variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            port_template='full_open', arrangement='cross', method='qlognehvi',
            n_init=2, n_iter=2, q_batch=1, seed=11, workers=1,
        )
        assert brep['status'] == 'failed'
        assert brep['stop_reason'] == 'insufficient_usable_initial_designs'

        for mode_tag in ('analytic', 'failure_radius'):
            fdir = tmp_path / f'r4_h1_bo_forged_{mode_tag}'
            shutil.copytree(bo_dir, fdir)
            bdoc = json.loads((fdir / 'optimization.json').read_text(encoding='utf-8'))
            bdoc['status'] = 'paused'
            bdoc['stage'] = 'fine_check'
            bdoc['stop_reason'] = 'candidate_pool_exhausted'
            bdoc['iteration'] = 1
            bdoc['ref_point'] = [0.95, -1.05]
            gens = (2560, 9216, 18432)
            tot_pool = sum(gens)
            ex_a = tot_pool if mode_tag == 'analytic' else 0
            ex_f = tot_pool if mode_tag == 'failure_radius' else 0
            rc_tot = {**zero_rc, 'bounds_cell_grid_mass_vol': ex_a}
            bdoc['analytic_prescreen']['iterations'] = [{
                'iteration': 1, 'pool_total': tot_pool, 'pool_feasible': 0,
                'excluded_dedupe': 0, 'excluded_failure_radius': ex_f, 'excluded_analytic': ex_a,
                'rejection_counts': rc_tot, 'replaced_feasible': 0, 'rounds_used': 3,
                'rounds': [
                    {
                        'round': r_i, 'generated': g, 'excluded_dedupe': 0,
                        'excluded_failure_radius': g if mode_tag == 'failure_radius' else 0,
                        'excluded_analytic': g if mode_tag == 'analytic' else 0,
                        'rejection_counts': {**zero_rc, 'bounds_cell_grid_mass_vol': g if mode_tag == 'analytic' else 0},
                        'surviving': 0,
                    }
                    for r_i, g in enumerate(gens, 1)
                ],
                'has_feasible_anchors': True,
                'exclusion_ratio': float(ex_a / tot_pool),
            }]
            init_b = bdoc['analytic_prescreen']['initial']
            tt = init_b['seed_tested'] + init_b['sobol_tested'] + tot_pool
            te = init_b['seed_excluded_analytic'] + init_b['sobol_excluded_analytic'] + ex_a
            bdoc['analytic_prescreen']['total_tested'] = tt
            bdoc['analytic_prescreen']['total_excluded_analytic'] = te
            bdoc['analytic_prescreen']['analytic_exclusion_ratio'] = te / tt
            bdoc['analytic_prescreen']['rejection_counts'] = {
                s: int(init_b['rejection_counts'][s]) + int(rc_tot[s]) for s in init_b['rejection_counts']
            }
            pfc.apply_parametric_recommendations(bdoc)
            (fdir / 'optimization.json').write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')

            dst_b = tmp_path / f'r4_h1_bo_dst_{mode_tag}'
            with pytest.raises(ValueError, match='two distinct usable initial designs'):
                opt.resume_parametric_optimization(fdir / 'optimization.json', output_dir=dst_b, workers=1)
            assert not dst_b.exists()
            with pytest.raises(pfc.FineCheckEvidenceError, match='two distinct usable initial designs'):
                pfc.audit_fine_check_evidence(fdir, bdoc, strict=True, allow_incomplete_study=True)
            bdoc_done = deepcopy(bdoc)
            bdoc_done['status'] = 'completed'
            bdoc_done['stage'] = 'finished'
            (fdir / 'optimization.json').write_text(json.dumps(bdoc_done, indent=2) + '\n', encoding='utf-8')
            with pytest.raises(pfc.FineCheckEvidenceError, match='two distinct usable initial designs'):
                pfc.audit_fine_check_evidence(fdir, bdoc_done, strict=True)
            with pytest.raises(ValueError, match='two distinct usable initial designs'):
                opt.validate_completed_parametric_archive(fdir)


def test_hardening_r4_h2_hard_geometry_bounds_strict_vs_non_hard_margin(tmp_path, monkeypatch):
    """Hardening r4 H2: Hard geometry bounds (cell length, wall thickness) enforce exact endpoints and reject 1-ULP outside."""
    import math
    import shutil

    study_dir = tmp_path / 'r4_h2_geom'
    _build_synthetic_study(
        study_dir,
        n_designs=1,
        coarse_specs={0: {'formal': True, 'exploration': False}},
        monkeypatch=monkeypatch,
    )
    rep = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))

    geom_cases = [
        ('cell_length', ['geometry', 'L_field_m'], 'L_cell', 'mm', 4.0, 8.0),
        ('wall_thickness', ['geometry', 't_wall_m'], 't_wall', 'mm', 0.4, 2.0),
    ]
    for name, source, qty, unit, lo, hi in geom_cases:
        # 1. Legal exact endpoints (observed_min == lo, observed_max == hi) with within_original PASS everywhere.
        ok_dir = tmp_path / f'r4_h2_{name}_exact'
        shutil.copytree(study_dir, ok_dir)
        bp = ok_dir / 'design_0000' / 'batch.json'
        bdoc = json.loads(bp.read_text(encoding='utf-8'))
        bdoc['conditions'][0]['claims']['ranges'].append({
            'group': 'geometry',
            'side': 'solid',
            'quantity': qty,
            'source': source,
            'unit': unit,
            'status': 'within_original',
            'observed_min': lo,
            'observed_max': hi,
            'allowed_min': lo,
            'allowed_max': hi,
            'bounds_status': 'recorded',
            'extrapolated': False,
            'study_exception': False,
        })
        bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
        pfc.audit_fine_check_evidence(ok_dir, rep, strict=True)
        assert opt.validate_completed_parametric_archive(ok_dir)['status'] == 'completed'
        assert read_record(ok_dir / 'optimization.json')['body']['status'] == 'completed'
        assert export_pareto_data(rep, tmp_path / f'r4_h2_{name}_ok.csv', study_dir=ok_dir)['n_usable'] == 1

        # 2. 1 ULP outside hi or lo (keeping within_original or within_margin) REJECTED everywhere before publish.
        for bad_tag, omin, omax, st in (
            ('hi_1ulp_orig', lo, math.nextafter(hi, math.inf), 'within_original'),
            ('lo_1ulp_orig', math.nextafter(lo, -math.inf), hi, 'within_original'),
            ('hi_1ulp_margin', lo, math.nextafter(hi, math.inf), 'within_margin'),
            ('lo_1ulp_margin', math.nextafter(lo, -math.inf), hi, 'within_margin'),
        ):
            bad_dir = tmp_path / f'r4_h2_{name}_{bad_tag}'
            shutil.copytree(ok_dir, bad_dir)
            bbp = bad_dir / 'design_0000' / 'batch.json'
            bbdoc = json.loads(bbp.read_text(encoding='utf-8'))
            rng = bbdoc['conditions'][0]['claims']['ranges'][-1]
            rng['observed_min'] = omin
            rng['observed_max'] = omax
            rng['status'] = st
            bbp.write_text(json.dumps(bbdoc, indent=2) + '\n', encoding='utf-8')
            before_opt = (bad_dir / 'optimization.json').read_bytes()

            with pytest.raises(pfc.FineCheckEvidenceError):
                pfc.audit_fine_check_evidence(bad_dir, rep, strict=True)
            with pytest.raises(ValueError):
                opt.validate_completed_parametric_archive(bad_dir)
            with pytest.raises(pfc.FineCheckEvidenceError):
                pfc.verify_parametric_design(bad_dir, 0, workers=1)
            assert (bad_dir / 'optimization.json').read_bytes() == before_opt
            with pytest.raises(pfc.FineCheckEvidenceError):
                export_pareto_data(rep, tmp_path / f'r4_h2_{name}_{bad_tag}.csv', study_dir=bad_dir)
            with pytest.raises(Exception):
                read_record(bad_dir / 'optimization.json')


@pytest.mark.parametrize('method_name', ['sobol', 'qlognehvi'])
def test_hardening_r4_h4_finished_exhausted_immediate_pause_reopen_and_unchecked_pvs(tmp_path, monkeypatch, method_name):
    """Hardening r4 H4: Resuming a finished exhausted archive with immediate pause reopens and finishes with no extra proposals."""
    if method_name == 'qlognehvi':
        pytest.importorskip('botorch')
    from tm1.applications.optimization.parametric_space import ParametricSpace
    from tm1.run_control.paused_run import PausedRun

    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}
    real_screen = ParametricSpace.screen_candidates_with_stats
    eval_count = {'n': 0}

    def _exhaust_after_3(self, x_mat, **kw):
        if eval_count['n'] >= 3:
            n_rows = int(np.asarray(x_mat).shape[0])
            return np.zeros(n_rows, dtype=bool), {
                'rejection_counts': {
                    'bounds_cell_grid_mass_vol': n_rows,
                    'speed': 0, 'l1c_inlet_re': 0, 'l1a_air_df': 0, 'l1b_rounded': 0,
                },
                'stage_codes': np.ones(n_rows, dtype=np.int8),
                'scalar_fallback_count': 0, 'n_total': n_rows,
            }
        return real_screen(self, x_mat, **kw)

    def _coarse_eval(conditions, *, output_dir, **kwargs):
        eval_count['n'] += 1
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True, policy=pol,
        )

    def _fine_ok(conditions, *, output_dir, **kwargs):
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True, policy=pol,
        )

    fin_dir = tmp_path / f'r4_h4_fin_{method_name}'
    repause_dir = tmp_path / f'r4_h4_repause_{method_name}'
    cont_dir = tmp_path / f'r4_h4_cont_{method_name}'
    monkeypatch.setattr(ParametricSpace, 'screen_candidates_with_stats', _exhaust_after_3)
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _coarse_eval)
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fine_ok)

    finished = opt.run_parametric_optimization(
        conds, output_dir=fin_dir, variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open', arrangement='cross', method=method_name,
        n_init=2, n_iter=2, q_batch=1, seed=7, workers=1,
        fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0},
    )
    assert finished['status'] == 'completed'
    assert finished['stage'] == 'finished'
    assert finished['stop_reason'] == 'candidate_pool_exhausted'
    assert len(finished['proposals']) == 1
    checked_idx = int(next(iter(finished['fine_checks'].keys())))
    unchecked_indices = [r['index'] for r in finished['history'] if r['index'] != checked_idx]
    assert unchecked_indices

    # Immediate pause when resuming the finished archive must stay reopenable and strictly auditable.
    eval_count['n'] = 0
    with pytest.raises(PausedRun):
        opt.resume_parametric_optimization(
            fin_dir / 'optimization.json', output_dir=repause_dir, workers=1, pause_check=lambda: True,
        )
    rp_doc = read_record(repause_dir / 'optimization.json')['body']
    assert rp_doc['status'] == 'paused'
    assert rp_doc['stage'] == 'fine_check'
    assert rp_doc['stop_reason'] == 'candidate_pool_exhausted'
    assert rp_doc['iteration'] == 2
    assert len(rp_doc['proposals']) == 1
    assert [it['iteration'] for it in rp_doc['analytic_prescreen']['iterations']] == [1, 2]
    pfc.audit_fine_check_evidence(repause_dir, rp_doc, strict=True, allow_incomplete_study=True)

    # Continuing from the repaused checkpoint completes cleanly with zero extra proposals and preserves pvs distinction.
    eval_count['n'] = 0
    cont = opt.resume_parametric_optimization(repause_dir / 'optimization.json', output_dir=cont_dir, workers=1)
    assert cont['status'] == 'completed'
    assert cont['stage'] == 'finished'
    assert cont['stop_reason'] == 'candidate_pool_exhausted'
    assert len(cont['proposals']) == 1
    assert [it['iteration'] for it in cont['analytic_prescreen']['iterations']] == [1, 2]
    assert cont['recommended_indices'] == finished['recommended_indices']
    assert cont['history'][checked_idx]['point_verification_status'] == finished['history'][checked_idx]['point_verification_status']
    for uidx in unchecked_indices:
        assert cont['history'][uidx]['point_verification_status'] == 'pending_fine_check'
    pfc.audit_fine_check_evidence(cont_dir, cont, strict=True)
    eval_count['n'] = 0
    assert opt.validate_completed_parametric_archive(cont_dir)['status'] == 'completed'

    # Normal (non-exhausted) resume still writes pending_fine_check for unchecked rows.
    monkeypatch.setattr(ParametricSpace, 'screen_candidates_with_stats', real_screen)
    norm_src = tmp_path / f'r4_h4_norm_src_{method_name}'
    norm_dst = tmp_path / f'r4_h4_norm_dst_{method_name}'
    eval_count['n'] = 0
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds, output_dir=norm_src, variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            port_template='full_open', arrangement='cross', method=method_name,
            n_init=2, n_iter=1, q_batch=1, seed=7, workers=1,
            pause_check=lambda: eval_count['n'] >= 2,
        )
    norm_done = opt.resume_parametric_optimization(norm_src / 'optimization.json', output_dir=norm_dst, workers=1)
    assert all(r['point_verification_status'] == 'pending_fine_check' for r in norm_done['history'])


@pytest.mark.parametrize('method_name', ['sobol', 'qlognehvi'])
def test_hardening_r4_h5_exact_constraint_checks_on_exhausted_resume_and_audit(tmp_path, monkeypatch, method_name):
    """Hardening r4 H5: Missing or 1-ULP-shifted constraint_checks rejects on exhausted resume and strict audit without new solves."""
    import math
    import shutil
    if method_name == 'qlognehvi':
        pytest.importorskip('botorch')
    from tm1.applications.optimization.parametric_space import ParametricSpace
    from tm1.run_control.paused_run import PausedRun

    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}}
    real_screen = ParametricSpace.screen_candidates_with_stats
    eval_count = {'n': 0}

    def _exhaust_after_3(self, x_mat, **kw):
        if eval_count['n'] >= 3:
            n_rows = int(np.asarray(x_mat).shape[0])
            return np.zeros(n_rows, dtype=bool), {
                'rejection_counts': {
                    'bounds_cell_grid_mass_vol': n_rows,
                    'speed': 0, 'l1c_inlet_re': 0, 'l1a_air_df': 0, 'l1b_rounded': 0,
                },
                'stage_codes': np.ones(n_rows, dtype=np.int8),
                'scalar_fallback_count': 0, 'n_total': n_rows,
            }
        return real_screen(self, x_mat, **kw)

    def _coarse_eval(conditions, *, output_dir, **kwargs):
        eval_count['n'] += 1
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        return _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True, policy=pol,
        )

    def _fine_pause(conditions, *, output_dir, **kwargs):
        pol = {k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')}
        _write_fake_batch(
            Path(output_dir), conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 64000.0, 'Q_cold': 64000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=True, policy=pol,
        )
        raise PausedRun(Path(output_dir) / 'batch.json')

    src_dir = tmp_path / f'r4_h5_src_{method_name}'
    monkeypatch.setattr(ParametricSpace, 'screen_candidates_with_stats', _exhaust_after_3)
    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _coarse_eval)
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fine_pause)

    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds, output_dir=src_dir, variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            port_template='full_open', arrangement='cross', method=method_name,
            n_init=2, n_iter=2, q_batch=1, seed=7, workers=1,
            fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0},
        )

    fine_calls = {'n': 0}

    def _fine_spy(*args, **kwargs):
        fine_calls['n'] += 1
        raise AssertionError('Tampered constraint_checks must fail before running fine checks')

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fine_spy)

    for tamper_name in ('missing_cc', 'ulp_shift_cc'):
        tdir = tmp_path / f'r4_h5_{tamper_name}_{method_name}'
        dst_dir = tmp_path / f'r4_h5_dst_{tamper_name}_{method_name}'
        shutil.copytree(src_dir, tdir)
        doc = json.loads((tdir / 'optimization.json').read_text(encoding='utf-8'))
        if tamper_name == 'missing_cc':
            doc['history'][0].pop('constraint_checks')
        else:
            q_val = float(doc['history'][0]['constraint_checks']['C1']['Q_W'])
            doc['history'][0]['constraint_checks']['C1']['Q_W'] = math.nextafter(q_val, -math.inf)
        (tdir / 'optimization.json').write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')

        eval_count['n'] = 0
        with pytest.raises(ValueError, match='constraint checks'):
            opt.resume_parametric_optimization(tdir / 'optimization.json', output_dir=dst_dir, workers=1)
        assert fine_calls['n'] == 0
        with pytest.raises(pfc.FineCheckEvidenceError, match='constraint_checks'):
            pfc.audit_fine_check_evidence(tdir, doc, strict=True, allow_incomplete_study=True)

        # Also check completed copy rejects publish, export, and read_record before any write.
        done_doc = deepcopy(doc)
        done_doc['status'] = 'completed'
        done_doc['stage'] = 'finished'
        (tdir / 'optimization.json').write_text(json.dumps(done_doc, indent=2) + '\n', encoding='utf-8')
        before_bytes = (tdir / 'optimization.json').read_bytes()
        with pytest.raises(pfc.FineCheckEvidenceError, match='constraint_checks'):
            pfc.verify_parametric_design(tdir, 0, workers=1)
        assert (tdir / 'optimization.json').read_bytes() == before_bytes
        assert fine_calls['n'] == 0
        with pytest.raises(pfc.FineCheckEvidenceError, match='constraint_checks'):
            export_pareto_data(done_doc, tmp_path / f'r4_h5_{tamper_name}_{method_name}.csv', study_dir=tdir)
        with pytest.raises(Exception):
            read_record(tdir / 'optimization.json')


def test_followup_item1_bo_dp_2pct_audit_and_g4_g3_replay(tmp_path, monkeypatch):
    """Item 1: G4-G3 #31 (dP_cold=1.0079%) passes under 2% dP tol; audit catches tamper; within_margin still flips."""
    study_dir = tmp_path / 'item1_g4_g3'
    coarse_specs = {
        0: {'Q_cold': 65000.0, 'dP_A': 12000.0, 'dP_B': 8000.0, 'formal': False, 'exploration': True, 'transfer_flags': ['A:size_transfer']},
        1: {'Q_cold': 66000.0, 'dP_A': 13000.0, 'dP_B': 8000.0, 'formal': False, 'exploration': True, 'transfer_flags': ['A:size_transfer']},
    }
    _build_synthetic_study(
        study_dir, n_designs=2, coarse_specs=coarse_specs,
        allow_calibration_transfer=True, monkeypatch=monkeypatch,
    )

    def _run_dp_1p0079(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = out_p.name.startswith('.staging_coarse_')
        # Exact G4-G3 #31 ratio: Q diff 0.0012%, dP_hot diff 0.1716%, dP_cold diff 1.0079%.
        dp_b = 8080.632 if is_rc else 8000.0
        dp_a = 12020.592 if is_rc else 12000.0
        q_val = 65000.78 if is_rc else 65000.0
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': q_val, 'Q_cold': q_val, 'dP_A': dp_a, 'dP_B': dp_b},
            formal=False, exploration=True, transfer_flags=['A:size_transfer'],
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _run_dp_1p0079)
    rep = pfc.verify_parametric_design(study_dir, 0, workers=1)
    fc0 = rep['fine_checks']['0']
    assert fc0['point_verification_status'] == 'passed_exploration'
    assert fc0['fine_metric_tol'] == 0.01
    assert fc0['fine_dp_metric_tol'] == 0.02
    assert fc0['comparison']['dp_tolerance_rel'] == 0.02
    assert fc0['comparison']['within_tolerance'] is True
    assert pfc.audit_fine_check_evidence(study_dir, rep, strict=True)['valid'] is True

    # Design 1: dP_cold = 1.2788% (within 2%) BUT fine water property within_margin -> MUST still flip.
    def _run_within_margin(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = out_p.name.startswith('.staging_coarse_')
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {
                'Q_hot': 66000.0, 'Q_cold': 66000.0,
                'dP_A': 13000.0, 'dP_B': 8102.304 if is_rc else 8000.0,
            },
            formal=False, exploration=True if is_rc else False,
            transfer_flags=['A:size_transfer'],
            unapproved_rejects=[] if is_rc else ['unapproved_extrapolation:final:B:property/water_density:within_margin'],
            fail_stage=None if is_rc else 'qualification',
            fail_kind=None if is_rc else 'applicability',
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _run_within_margin)
    rep1 = pfc.verify_parametric_design(study_dir, 1, workers=1)
    assert rep1['fine_checks']['1']['point_verification_status'] == 'flipped'
    assert any('eligibility_flip_on_fine_grid' in r for r in rep1['fine_checks']['1']['flip_reasons'])

    # Tampering or deleting fine_dp_metric_tol in fine_check.json MUST fail strict audit.
    import shutil
    fc0_path = study_dir / fc0['record_file']
    orig_fc0 = json.loads(fc0_path.read_text(encoding='utf-8'))
    for bad_doc in ({**orig_fc0, 'fine_dp_metric_tol': 0.01}, {k: v for k, v in orig_fc0.items() if k != 'fine_dp_metric_tol'}):
        tdir = tmp_path / f'tamper_{"del" if "fine_dp_metric_tol" not in bad_doc else "val"}'
        shutil.copytree(study_dir, tdir)
        t_fc = tdir / fc0['record_file']
        t_fc.write_text(json.dumps(bad_doc, indent=2) + '\n', encoding='utf-8')
        t_rec = json.loads((tdir / 'optimization.json').read_text(encoding='utf-8'))
        t_rec['fine_checks']['0']['record_sha256'] = pfc._sha256_file(t_fc)
        if 'fine_dp_metric_tol' in bad_doc:
            t_rec['fine_checks']['0']['fine_dp_metric_tol'] = bad_doc['fine_dp_metric_tol']
        else:
            t_rec['fine_checks']['0'].pop('fine_dp_metric_tol', None)
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.audit_fine_check_evidence(tdir, t_rec, strict=True)


def test_followup_r2_h1_reject_tolerance_mismatch_and_audit(tmp_path, monkeypatch):
    """r2 H1: reject tolerance changes on existing studies before any write; audit/archive read enforce study config."""
    import shutil
    from tm1.applications.optimization import parametric_optimizer as opt

    coarse_specs = {
        0: {'Q_cold': 65000.0, 'dP_A': 12000.0, 'dP_B': 8000.0, 'formal': False, 'exploration': True, 'transfer_flags': ['A:size_transfer']},
        1: {'Q_cold': 66000.0, 'dP_A': 13000.0, 'dP_B': 8000.0, 'formal': False, 'exploration': True, 'transfer_flags': ['A:size_transfer']},
    }

    def _run_dp_1p0079(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = out_p.name.startswith('.staging_coarse_')
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {
                'Q_hot': 65000.78 if is_rc else 65000.0, 'Q_cold': 65000.78 if is_rc else 65000.0,
                'dP_A': 12020.592 if is_rc else 12000.0, 'dP_B': 8080.632 if is_rc else 8000.0,
            },
            formal=False, exploration=True, transfer_flags=['A:size_transfer'],
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    def _tree_snapshot(root: Path) -> tuple[bytes, list[str]]:
        return (
            (root / 'optimization.json').read_bytes(),
            sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.name != '.tm1-study.lock'),
        )

    # 1. Auto then auto (both exhausted budget k_fine=1 and expanded k_fine=2) MUST reject before any write.
    study_auto = tmp_path / 'h1_auto_auto'
    _build_synthetic_study(
        study_auto, n_designs=2, coarse_specs=coarse_specs,
        allow_calibration_transfer=True, monkeypatch=monkeypatch,
    )
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _run_dp_1p0079)
    cfg_2pct = {'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0, 'fine_metric_tol': 0.01, 'fine_dp_metric_tol': 0.02}
    rep = pfc.run_automatic_fine_checks(study_auto, fine_check=cfg_2pct, workers=1)
    assert rep['recommended_indices'] == [0]
    assert rep['recommendation_revision'] == 1
    snap_before = _tree_snapshot(study_auto)

    for bad_cfg in (
        {**cfg_2pct, 'fine_dp_metric_tol': 0.01},
        {**cfg_2pct, 'k_fine': 2, 'fine_dp_metric_tol': 0.01},
        {**cfg_2pct, 'fine_metric_tol': 0.005},
    ):
        with pytest.raises(pfc.FineCheckBudgetConflictError, match='new study'):
            pfc.run_automatic_fine_checks(study_auto, fine_check=bad_cfg, workers=1)
        assert _tree_snapshot(study_auto) == snap_before

    # Unchanged-tolerance control succeeds and preserves recommendation & revision.
    rep_same = pfc.run_automatic_fine_checks(study_auto, fine_check=cfg_2pct, workers=1)
    assert rep_same['recommended_indices'] == [0]
    assert rep_same['recommendation_revision'] == 1
    assert pfc.audit_fine_check_evidence(study_auto, rep_same, strict=True)['valid'] is True
    assert opt.validate_completed_parametric_archive(study_auto)['recommended_indices'] == [0]

    # 2. On-demand then auto (study starts with fine_check=None) MUST reject tighter tolerance before any write.
    study_od = tmp_path / 'h1_ondemand_auto'
    _build_synthetic_study(
        study_od, n_designs=2, coarse_specs=coarse_specs,
        allow_calibration_transfer=True, monkeypatch=monkeypatch,
    )
    rep_od = pfc.verify_parametric_design(study_od, 0, fine_metric_tol=0.01, fine_dp_metric_tol=0.02, workers=1)
    assert rep_od['recommended_indices'] == [0]
    snap_od = _tree_snapshot(study_od)

    with pytest.raises(pfc.FineCheckBudgetConflictError, match='new study'):
        pfc.run_automatic_fine_checks(
            study_od,
            fine_check={'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0, 'fine_dp_metric_tol': 0.005},
            workers=1,
        )
    assert _tree_snapshot(study_od) == snap_od

    with pytest.raises(pfc.FineCheckBudgetConflictError, match='new study'):
        pfc.verify_parametric_design(study_od, 1, fine_dp_metric_tol=0.005, workers=1)
    assert _tree_snapshot(study_od) == snap_od

    rep_od_ok = pfc.run_automatic_fine_checks(study_od, fine_check=cfg_2pct, workers=1)
    assert rep_od_ok['recommended_indices'] == [0]
    assert pfc.audit_fine_check_evidence(study_od, rep_od_ok, strict=True)['valid'] is True

    # 3. Strict audit and public completed-archive read reject point vs study-config tolerance mismatch.
    for key_t, val_t in (('fine_dp_metric_tol', 0.01), ('fine_metric_tol', 0.005)):
        tdir = tmp_path / f'h1_audit_{key_t}'
        shutil.copytree(study_auto, tdir)
        trec = json.loads((tdir / 'optimization.json').read_text(encoding='utf-8'))
        trec['fine_check_config'][key_t] = val_t
        (tdir / 'optimization.json').write_text(json.dumps(trec, indent=2) + '\n', encoding='utf-8')
        with pytest.raises(pfc.FineCheckEvidenceError, match='tolerances disagree'):
            pfc.audit_fine_check_evidence(tdir, trec, strict=True)
        with pytest.raises(Exception):
            opt.validate_completed_parametric_archive(tdir)


def test_followup_r3_m1_readonly_tolerance_precheck_no_snapshot_parent_or_lock(tmp_path, monkeypatch):
    """r3 R2-M1: tolerance conflict rejects read-only before snapshot, parent dir creation, or lock creation."""
    from tm1.applications.optimization import optimization_job as opt_job
    from tm1.run_control.module_ports import RunControl

    coarse_specs = {
        0: {'Q_cold': 65000.0, 'dP_A': 12000.0, 'dP_B': 8000.0, 'formal': False, 'exploration': True, 'transfer_flags': ['A:size_transfer']},
        1: {'Q_cold': 66000.0, 'dP_A': 13000.0, 'dP_B': 8000.0, 'formal': False, 'exploration': True, 'transfer_flags': ['A:size_transfer']},
    }

    def _run_dp_1p0079(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = out_p.name.startswith('.staging_coarse_')
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {
                'Q_hot': 65000.78 if is_rc else 65000.0, 'Q_cold': 65000.78 if is_rc else 65000.0,
                'dP_A': 12020.592 if is_rc else 12000.0, 'dP_B': 8080.632 if is_rc else 8000.0,
            },
            formal=False, exploration=True, transfer_flags=['A:size_transfer'],
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    study_src = tmp_path / 'r3_m1_src'
    _build_synthetic_study(
        study_src, n_designs=2, coarse_specs=coarse_specs,
        allow_calibration_transfer=True, monkeypatch=monkeypatch,
    )
    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _run_dp_1p0079)
    cfg_2pct = {'enabled': True, 'k_fine': 1, 'max_extra_after_flips': 0, 'fine_metric_tol': 0.01, 'fine_dp_metric_tol': 0.02}
    pfc.run_automatic_fine_checks(study_src, fine_check=cfg_2pct, workers=1)

    # Publish a clean copy via output_dir so it has NO .tm1-study.lock file.
    pub_copy = tmp_path / 'r3_m1_published'
    rep_pub = pfc.run_automatic_fine_checks(study_src, output_dir=pub_copy, fine_check=cfg_2pct, workers=1)
    assert rep_pub['recommended_indices'] == [0]
    assert not (pub_copy / '.tm1-study.lock').exists()

    # Guard both snapshot and lock helpers so any call during conflict fails immediately.
    def _forbid_snapshot(*args, **kwargs):
        raise AssertionError('_snapshot_study_readonly_to_staging must not run on tolerance conflict')

    def _forbid_lock(*args, **kwargs):
        raise AssertionError('_acquire_study_lock must not run on tolerance conflict')

    class _Ctx:
        cli = False
        job_directory = None
        emit = None
        control = RunControl()
        cause = None

    with monkeypatch.context() as mp:
        mp.setattr(pfc, '_snapshot_study_readonly_to_staging', _forbid_snapshot)
        mp.setattr(pfc, '_acquire_study_lock', _forbid_lock)

        # 1. Both single and auto with output_dir under a non-existent parent MUST fail read-only.
        for mode_name, extra in (('single', {'design_index': 1}), ('auto', {'k_fine': 1, 'max_extra_after_flips': 0})):
            missing_parent = tmp_path / f'never_created_{mode_name}'
            out_dir = missing_parent / 'target'
            res = opt_job.fine_check(
                {'study_dir': str(pub_copy), 'mode': mode_name, 'output_dir': str(out_dir), 'fine_dp_metric_tol': 0.015, **extra},
                _Ctx(),
            )
            assert res['state'] == 'failed' and res['error']['code'] == 'job.state_conflict'
            assert not missing_parent.exists()
            assert not (pub_copy / '.tm1-study.lock').exists()

        # 2. Both single and auto in-place on lock-free published copy MUST fail without creating .tm1-study.lock.
        with pytest.raises(pfc.FineCheckBudgetConflictError, match='new study'):
            pfc.verify_parametric_design(pub_copy, 1, fine_dp_metric_tol=0.015, workers=1)
        assert not (pub_copy / '.tm1-study.lock').exists()

        with pytest.raises(pfc.FineCheckBudgetConflictError, match='new study'):
            pfc.run_automatic_fine_checks(
                pub_copy, fine_check={**cfg_2pct, 'fine_dp_metric_tol': 0.01}, workers=1,
            )
        assert not (pub_copy / '.tm1-study.lock').exists()

    # 3. Valid same-tolerance request still succeeds unchanged.
    rep_ok = pfc.run_automatic_fine_checks(pub_copy, fine_check=cfg_2pct, workers=1)
    assert rep_ok['recommended_indices'] == [0]
    assert rep_ok['recommendation_revision'] == 1
