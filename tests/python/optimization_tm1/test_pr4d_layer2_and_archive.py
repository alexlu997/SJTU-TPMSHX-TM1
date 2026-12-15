"""PR 4d automated tests for Layer 2 (gp_failure_handling_v1), negative controls, cross-thread resume, and archives.

Covers Plan Rev 2.3 section 6 items 5 and 6, including all ported PR 4b2 (0bd604d4) mechanism
and negative-control tests plus the 6th negative control (0-failure proactive water subcooling),
no_fittable_channel, updated low-Re allowlist, bidirectional cross-thread resume, and strict
pre-4d legacy archive isolation.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
from threading import Event

import numpy as np
import pytest

from tm1.applications.optimization import parametric_fine_check as pfc
from tm1.applications.optimization import parametric_optimizer as opt
from tm1.applications.optimization.parametric_objectives import validate_parametric_requirements
from tm1.applications.optimization.parametric_space import (
    PRESCREEN_REJECTION_STAGES,
    build_parametric_space,
)
from tm1.data_types.compute_config import (
    ComputeConfig,
    FluidConfig,
    GeometryConfig,
    SolverConfig,
)
from tm1.data_types.metric_spec import MetricSpec, full_metric_version
from tm1.data_types.performance_result import MetricValue, PerformanceResult
from tm1.applications.optimization.parametric_optimizer import PausedRun


# ---------------------------------------------------------------------------
# Shared test helpers (self-contained so Base and BO suites stay independent)
# ---------------------------------------------------------------------------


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


def _air_water_3d_config(*, Nx: int = 8, Ny: int = 6, Nz: int = 4, df_mode: str = 'cfd_smooth') -> ComputeConfig:
    base = ComputeConfig()
    return ComputeConfig(
        geometry=GeometryConfig(
            tpms='Gyroid', L_dom_m=1.0, H_dom_m=0.5, Lz_m=0.5,
            L_cell_mm=7.0, t_wall_mm=0.6, k_s_W_mK=16.0, delta_levelset=0.0,
        ),
        fluid_A=FluidConfig(type='air', T_in_K=422.0, P_in_Pa=192362.0, u_mps=6.0),
        fluid_B=FluidConfig(type='water', T_in_K=300.0, P_in_Pa=101325.0, u_mps=0.15),
        solver=SolverConfig(Nx=Nx, Ny=Ny, Nz=Nz),
        flags=replace(base.flags, port_wall_refine=False),
        df_mode=df_mode,
    )


def _make_low_re_elig(
    *,
    share_a: float | None = 0.0,
    share_b: float | None = 0.02,
    formal: bool = False,
    exploration: bool = True,
    unapproved_rejects: list[str] | None = None,
    transfer_flags: list[str] | None = None,
) -> dict[str, object]:
    return {
        'design_eligible': formal,
        'strict_optimization_passed': formal,
        'research_admitted': formal or exploration,
        'formal_eligible': formal,
        'exploration_eligible': exploration,
        'exceptions_used': ['low_re_corners'] if (exploration and not formal) else [],
        'transfer_flags': list(transfer_flags or []),
        'transfer_sources': {},
        'extrapolation_flags': [],
        'unapproved_rejects': list(unapproved_rejects or []),
        'low_re_heat_share': {'A': share_a, 'B': share_b},
        'drag_sources': {'A': 'synthetic', 'B': 'synthetic'},
    }


def _make_water_margin_entry(margin_lo: float | None, *, stage: str | None = 'raw_coarse') -> dict[str, object]:
    if margin_lo is None:
        rec = {
            'margin_min_lo_K': None,
            'margin_min_hi_K': None,
            'bracket_width_K': None,
            'tmax_K': None,
            'p_at_tmax_Pa': None,
            'p_min_Pa': None,
            'pressure_field': 'P_report_B',
            'status': 'diagnostic_unavailable',
            'diagnostic_error': 'simulated diagnostic unavailable',
        }
    else:
        rec = {
            'margin_min_lo_K': float(margin_lo),
            'margin_min_hi_K': float(margin_lo + 0.01),
            'bracket_width_K': 0.01,
            'tmax_K': float(373.12 - margin_lo),
            'p_at_tmax_Pa': 101325.0,
            'p_min_Pa': 101325.0,
            'pressure_field': 'P_report_B',
            'status': 'available',
            'diagnostic_error': None,
        }
    if stage is not None:
        rec['stage'] = stage
    return rec


def _low_re_reject_tokens(side: str, share: float, limit: float = 0.05) -> list[str]:
    """Return allowed low-Re exceedance + within_margin tokens (NEVER outside_limit)."""
    return [
        f'{side}:low_re_heat_share_exceeds_5pct_cap({share:.5f}>{limit:g})',
        'design_reject:applicability',
        'optimization_reject:applicability',
        f'{side}: low Re heat share exceeds the limit',
        f'unapproved_extrapolation:final:{side}:nu/water/Gyroid:within_margin',
        f'unapproved_extrapolation:final:{side}:nu_raw/water/Gyroid:within_margin',
    ]


def _metric_val(name: str, value: float, unit: str) -> MetricValue:
    return MetricValue(
        value=float(value),
        spec=MetricSpec(name=name, unit=unit, definition_version=full_metric_version(name)),
        status='available',
    )


def _completed_batch_result(
    batch_conds,
    metrics_fn,
    *,
    formal: bool = True,
    water_margin_fn=None,
) -> dict:
    conditions = []
    summaries = {}
    for idx, (cid, cfg, ma, mb) in enumerate(batch_conds, start=1):
        m = metrics_fn(cid, cfg, ma, mb)
        q_cold = float(m['Q_cold'])
        q_hot = float(m.get('Q_hot', q_cold))
        dp_a = float(m['dP_A'])
        dp_b = float(m['dP_B'])
        perf_obj = PerformanceResult(
            result_id=f'perf-{cid}-{idx}',
            source_result_id=f'src-{cid}-{idx}',
            metrics={
                'Q_A': _metric_val('Q_A', q_hot, 'W'),
                'Q_B': _metric_val('Q_B', -q_cold, 'W'),
                'Q_hot': _metric_val('Q_hot', q_hot, 'W'),
                'Q_cold': _metric_val('Q_cold', q_cold, 'W'),
                'dP_A': _metric_val('dP_A', dp_a, 'Pa'),
                'dP_B': _metric_val('dP_B', dp_b, 'Pa'),
                'energy_imbalance_rel': _metric_val('energy_imbalance_rel', 0.0, '1'),
            },
        )
        perf_dict = {
            'metrics': {
                'Q_A': {'value': q_hot, 'unit': 'W', 'status': 'available'},
                'Q_B': {'value': -q_cold, 'unit': 'W', 'status': 'available'},
                'Q_hot': {'value': q_hot, 'unit': 'W', 'status': 'available'},
                'Q_cold': {'value': q_cold, 'unit': 'W', 'status': 'available'},
                'dP_A': {'value': dp_a, 'unit': 'Pa', 'status': 'available'},
                'dP_B': {'value': dp_b, 'unit': 'Pa', 'status': 'available'},
                'energy_imbalance_rel': {'value': 0.0, 'unit': '1', 'status': 'available'},
            }
        }
        elig = {
            'design_eligible': formal,
            'strict_optimization_passed': formal,
            'research_admitted': True,
            'formal_eligible': formal,
            'exploration_eligible': not formal,
            'exceptions_used': [] if formal else ['low_re_corners'],
            'transfer_flags': [],
            'transfer_sources': {},
            'extrapolation_flags': [],
            'unapproved_rejects': [],
            'low_re_heat_share': {'A': 0.0, 'B': 0.0},
            'drag_sources': {'A': 'synthetic', 'B': 'synthetic'},
        }
        wm_raw = None
        if water_margin_fn is not None:
            wm_raw = water_margin_fn(cid, cfg, ma, mb)
        row = {
            'condition_id': cid,
            'index': idx,
            'status': 'completed',
            'mass_flow_A_kg_s': float(ma),
            'mass_flow_B_kg_s': float(mb),
            'performance': perf_dict,
            'config_snapshot': cfg.to_dict(),
            'eligibility': deepcopy(elig),
            'drag_sources': {'A': 'synthetic', 'B': 'synthetic'},
        }
        wm_out = deepcopy(wm_raw) if wm_raw is not None else {'A': None, 'B': None}
        row['water_subcooling_margin'] = wm_out
        conditions.append(row)
        summaries[cid] = {
            'condition_id': cid,
            'status': 'completed',
            'performance': perf_obj,
            'config_snapshot': cfg.to_dict(),
            'eligibility': deepcopy(elig),
            'drag_sources': {'A': 'synthetic', 'B': 'synthetic'},
            'water_subcooling_margin': deepcopy(wm_out),
        }
    return {
        'format': 'condition_batch_v1',
        'backend': 'cpp',
        'status': 'completed',
        'conditions': conditions,
        'summaries': summaries,
        'results': [],
    }


def _failed_batch_result(batch_conds, *, failure_kind: str = 'not_converged', reason: str = 'failed') -> dict:
    conditions = []
    summaries = {}
    for idx, (cid, cfg, ma, mb) in enumerate(batch_conds, start=1):
        elig = {
            'design_eligible': False,
            'strict_optimization_passed': False,
            'research_admitted': False,
            'formal_eligible': False,
            'exploration_eligible': False,
            'exceptions_used': [],
            'transfer_flags': [],
            'transfer_sources': {},
            'extrapolation_flags': [],
            'unapproved_rejects': [reason],
            'low_re_heat_share': {'A': None, 'B': None},
            'drag_sources': {'A': 'synthetic', 'B': 'synthetic'},
        }
        row = {
            'condition_id': cid,
            'index': idx,
            'status': 'failed',
            'stage': 'qualification' if failure_kind == 'applicability' else 'solve',
            'failure_kind': failure_kind,
            'reason': reason if ':' in reason else f'ValueError: {reason}',
            'mass_flow_A_kg_s': float(ma),
            'mass_flow_B_kg_s': float(mb),
            'config_snapshot': cfg.to_dict(),
            'eligibility': deepcopy(elig),
            'drag_sources': {'A': 'synthetic', 'B': 'synthetic'},
            'water_subcooling_margin': {'A': None, 'B': None},
        }
        conditions.append(row)
        summaries[cid] = deepcopy(row)
    return {
        'format': 'condition_batch_v1',
        'backend': 'cpp',
        'status': 'failed',
        'reason': pfc._NORMAL_PHYSICAL_BATCH_FAILURE_REASON,
        'conditions': conditions,
        'summaries': summaries,
        'results': [],
    }


def _set_batch_cond_elig(res: dict, cid: str, elig: dict) -> None:
    for row in res.get('conditions', ()):
        if row['condition_id'] == cid:
            row['eligibility'] = deepcopy(elig)
    summaries = res.get('summaries')
    if isinstance(summaries, dict) and cid in summaries:
        summaries[cid]['eligibility'] = deepcopy(elig)


def _patch_fake_compact_batch(monkeypatch, handler):
    calls: list[dict] = []

    def _fake_eval(batch_conds, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        idx = int(out_p.name.split('_')[-1])
        res = handler(idx, batch_conds, out_p, kwargs)
        batch_in = [
            {
                'condition_id': cid,
                'config': cfg.to_dict(),
                'mass_flow_A_kg_s': float(ma),
                'mass_flow_B_kg_s': float(mb),
            }
            for cid, cfg, ma, mb in batch_conds
        ]
        (out_p / 'batch-input.json').write_text(json.dumps(batch_in, indent=2) + '\n', encoding='utf-8')
        doc = {
            'format': 'condition_batch_v1',
            'backend': 'cpp',
            'status': res['status'],
            'reason': res.get('reason'),
            'allow_nu_re_extrapolation': bool(kwargs.get('allow_nu_re_extrapolation', False)),
            'allow_low_re_corners': bool(kwargs.get('allow_low_re_corners', False)),
            'max_low_re_heat_share': float(kwargs.get('max_low_re_heat_share', 0.05)),
            'allow_df_speed_admission': bool(kwargs.get('allow_df_speed_admission', False)),
            'allow_calibration_transfer': bool(kwargs.get('allow_calibration_transfer', False)),
            'conditions': res['conditions'],
        }
        (out_p / 'batch.json').write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        calls.append({'index': idx, 'output_dir': out_p, 'status': res['status'], 'kwargs': kwargs})
        return res

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _fake_eval)
    return calls


# ---------------------------------------------------------------------------
# 1. Zero-failure BO & Sobol round-trip (Base + BO)
# ---------------------------------------------------------------------------


def test_pr4d_zero_failure_bo_and_sobol_roundtrip(tmp_path, monkeypatch):
    """Sobol round-trip (runs in Base without Torch) and zero-failure BO diagnostics in both modes."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}

    def metrics_fn(cid, c, ma, mb):
        return {
            'Q_cold': 68000.0 + 18000.0 * c.geometry.L_dom_m,
            'dP_A': 11000.0 + 4500.0 * c.geometry.L_dom_m / c.geometry.H_dom_m,
            'dP_B': 5500.0 + 1500.0 * c.geometry.H_dom_m,
        }

    calls = _patch_fake_compact_batch(
        monkeypatch,
        lambda idx, bc, rt, kw: _completed_batch_result(bc, metrics_fn),
    )

    # 1. Sobol positive round-trip (Base + BO, zero Torch required).
    sobol_dir = tmp_path / 'sobol_rt'
    sobol_rep = opt.run_parametric_optimization(
        conds,
        output_dir=sobol_dir,
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        method='sobol',
        n_init=2,
        n_iter=2,
        seed=7,
        workers=1,
    )
    assert all(c['kwargs'].get('collect_water_subcooling_margin') is True for c in calls)
    sobol_in = json.loads((sobol_dir / 'optimization-input.json').read_text(encoding='utf-8'))
    assert sobol_in['failure_model'] == 'none'
    assert 'failure_model_summary' not in sobol_in
    assert sobol_in['layer1_prescreen_policy']['version'] == 'layer1_v1'
    assert sobol_in['layer1_prescreen_policy']['screen_rounded'] is True
    assert sobol_in['layer1_prescreen_policy']['screen_air_1d_df'] is True
    assert sobol_in['layer1_prescreen_policy']['screen_inlet_re'] is True
    assert sobol_rep['layer1_prescreen_policy'] == sobol_in['layer1_prescreen_policy']
    assert sobol_rep['failure_model'] == 'none'
    assert sobol_rep['failure_model_summary'] == {
        'model': 'none',
        'activation': 'none',
        'p_min': None,
        'water_subcooling_T_buf_K': None,
        'water_subcooling_activate_K': None,
        'fine_check_water_subcooling_tier_K': 15.0,
        'trigger_active_iterations': 0,
        'active_iterations': 0,
        'no_fittable_channel_iterations': 0,
        'margin_active_iterations': 0,
        'residual_active_iterations': 0,
        'fallback_iterations': 0,
        'total_failure_fit_elapsed_s': 0.0,
        'total_failure_eval_elapsed_s': 0.0,
    }
    assert tuple(sobol_rep['analytic_prescreen']['initial']['rejection_counts'].keys()) == PRESCREEN_REJECTION_STAGES
    for prop in sobol_rep['proposals']:
        assert 'sobol_cursor' in prop
        assert not opt._BO_PROPOSAL_ONLY_KEYS.intersection(prop.keys())
    validated_sobol = opt.validate_completed_parametric_archive(sobol_dir)
    assert validated_sobol['failure_model'] == 'none'

    # Standalone repeat from optimization-input.json alone (no adjacent optimization.json).
    alone_dir = tmp_path / 'sobol_input_only'
    alone_dir.mkdir()
    (alone_dir / 'optimization-input.json').write_bytes((sobol_dir / 'optimization-input.json').read_bytes())
    sobol_rep2 = opt.repeat_parametric_optimization(
        alone_dir / 'optimization-input.json',
        output_dir=tmp_path / 'sobol_repeat_out',
        on_output_created=lambda p: None,
        workers=1,
    )
    assert [p['x_decisions'] for p in sobol_rep2['proposals']] == [p['x_decisions'] for p in sobol_rep['proposals']]

    # 2. Zero-failure BO (qlognehvi & qlognei) when BoTorch is available.
    try:
        import botorch  # noqa: F401
    except ImportError:
        return

    for mode, method in (('pareto_q_dp', 'qlognehvi'), ('min_volume', 'qlognei')):
        bo_dir = tmp_path / f'bo_zero_fail_{mode}'
        rep = opt.run_parametric_optimization(
            conds,
            output_dir=bo_dir,
            variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.7, 1.3), (0.35, 0.65), (0.35, 0.65)),
            parametric_requirements={'objective_mode': mode, 'conditions': limits},
            method=method,
            n_init=3,
            n_iter=2,
            seed=7,
            workers=1,
        )
        inp = json.loads((bo_dir / 'optimization-input.json').read_text(encoding='utf-8'))
        assert inp['failure_model'] == 'gp_failure_handling_v1'
        assert 'failure_model_summary' not in inp
        assert rep['failure_model'] == 'gp_failure_handling_v1'
        assert rep['failure_model_summary'] == {
            'model': 'gp_failure_handling_v1',
            'activation': 'first_non_analytic_failure_or_water_subcooling_below_15K',
            'p_min': 0.70,
            'water_subcooling_T_buf_K': 5.0,
            'water_subcooling_activate_K': 15.0,
            'fine_check_water_subcooling_tier_K': 15.0,
            'trigger_active_iterations': 0,
            'active_iterations': 0,
            'no_fittable_channel_iterations': 0,
            'margin_active_iterations': 0,
            'residual_active_iterations': 0,
            'fallback_iterations': 0,
            'total_failure_fit_elapsed_s': 0.0,
            'total_failure_eval_elapsed_s': 0.0,
        }
        for idx, prop in enumerate(rep['proposals']):
            assert prop['failure_model_active'] is False
            assert prop['failure_fit_elapsed_s'] == 0.0
            assert prop['failure_eval_elapsed_s'] == 0.0
            assert prop['failure_train_usable'] == 3 + idx
            assert prop['failure_train_failed'] == 0
            assert prop['failure_margin_channels'] == []
            assert prop['failure_residual_active'] is False
            assert prop['failure_guard_mode'] == 'inactive'
            assert prop['failure_p_min'] is None
            assert prop['acq_values'] == prop['base_acq_values']
            assert prop['selected_p_usable'] is None
            assert prop['selected_log_p_usable'] is None
            assert prop['pool_p_usable_summary'] is None
        opt.validate_completed_parametric_archive(bo_dir)


# ---------------------------------------------------------------------------
# 2. Pure-Python channel extraction, allowlist, water proactive, no_fittable_channel (Base + BO)
# ---------------------------------------------------------------------------


def test_pr4d_channel_extraction_water_low_re_allowlist_and_no_fittable_pure_python():
    """Verify (kind, cid, side) keys, 0-fail water trigger, no_fittable_channel, dormant cap=1.0, and high-Re rejection."""
    tau = 0.05

    # 1. Zero-failure proactive water subcooling trigger (< 15 K) -> activates water channel with target (5.0 - margin).
    prefix_water_ok = [
        {'status': 'completed', 'x_decision': [0.8, 0.4], 'water_subcooling_margin': {'C1': {'A': None, 'B': _make_water_margin_entry(25.0)}}},
        {'status': 'completed', 'x_decision': [0.9, 0.4], 'water_subcooling_margin': {'C1': {'A': None, 'B': _make_water_margin_entry(18.0)}}},
        {'status': 'completed', 'x_decision': [1.0, 0.4], 'water_subcooling_margin': {'C1': {'A': None, 'B': _make_water_margin_entry(14.99)}}},
    ]
    d_w0 = opt._extract_failure_channels_from_prefix(
        prefix_water_ok, ('C1',), allow_low_re_corners=True, max_low_re_heat_share=1.0,
    )
    assert d_w0['trigger_active'] is True and d_w0['water_trigger_active'] is True and d_w0['n_failed'] == 0
    assert d_w0['active_channel_keys'] == [('water_subcooling', 'C1', 'B')]
    assert d_w0['active_channel_labels'] == ['water_subcooling:C1.B']
    assert d_w0['residual_active'] is False
    xs_w, gs_w = d_w0['margin_datasets'][('water_subcooling', 'C1', 'B')]
    assert len(xs_w) == 3
    assert gs_w == pytest.approx([5.0 - 25.0, 5.0 - 18.0, 5.0 - 14.99], abs=1e-12)

    # 1b. Exact boundary margin == 15.0 K does NOT trigger when n_failed == 0.
    prefix_water_15 = deepcopy(prefix_water_ok)
    prefix_water_15[2]['water_subcooling_margin']['C1']['B'] = _make_water_margin_entry(15.0)
    d_w15 = opt._extract_failure_channels_from_prefix(
        prefix_water_15, ('C1',), allow_low_re_corners=True, max_low_re_heat_share=1.0,
    )
    assert d_w15['trigger_active'] is False and d_w15['active_channel_labels'] == []

    # 2. no_fittable_channel: trigger_active=True (margin < 15 K, n_failed=0) yet spread <= 1e-3 K or < 2 obs.
    prefix_flat_w = [
        {'status': 'completed', 'x_decision': [0.8, 0.4], 'water_subcooling_margin': {'C1': {'A': None, 'B': _make_water_margin_entry(12.0)}}},
        {'status': 'completed', 'x_decision': [0.9, 0.4], 'water_subcooling_margin': {'C1': {'A': None, 'B': _make_water_margin_entry(12.0005)}}},
    ]
    d_flat = opt._extract_failure_channels_from_prefix(
        prefix_flat_w, ('C1',), allow_low_re_corners=True, max_low_re_heat_share=1.0,
    )
    assert d_flat['trigger_active'] is True and d_flat['active_channel_labels'] == [] and d_flat['residual_active'] is False

    # 3. Deterministic channel ordering: water_subcooling before low_re_heat_share; low_re dormant at cap=1.0.
    prefix_both = [
        {
            'status': 'completed', 'x_decision': [0.8, 0.4],
            'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.02)},
            'water_subcooling_margin': {'C1': {'A': None, 'B': _make_water_margin_entry(20.0)}},
        },
        {
            'status': 'completed', 'x_decision': [0.9, 0.4],
            'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.04)},
            'water_subcooling_margin': {'C1': {'A': None, 'B': _make_water_margin_entry(12.0)}},
        },
        {
            'status': 'failed', 'failure_kind': 'applicability', 'x_decision': [1.0, 0.4],
            'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.06, formal=False, exploration=False, unapproved_rejects=_low_re_reject_tokens('B', 0.06))},
            'water_subcooling_margin': {'C1': {'A': None, 'B': None}},
        },
    ]
    d_both_05 = opt._extract_failure_channels_from_prefix(
        prefix_both, ('C1',), allow_low_re_corners=True, max_low_re_heat_share=0.05,
    )
    assert d_both_05['active_channel_labels'] == ['water_subcooling:C1.B', 'low_re_heat_share:C1.B']
    assert d_both_05['residual_active'] is False  # pure low-Re fail explained by low_re_heat_share:C1.B

    d_both_10 = opt._extract_failure_channels_from_prefix(
        prefix_both, ('C1',), allow_low_re_corners=True, max_low_re_heat_share=1.0,
    )
    assert d_both_10['active_channel_labels'] == ['water_subcooling:C1.B']  # low_re dormant at cap=1.0!
    assert d_both_10['residual_active'] is True

    # 4. Updated low-Re allowlist: accepts exceeds_cap / exceeds_limit / within_margin,
    #    and NEVER exempts same-side high-Re `outside the permitted range` or `unapproved_nu_re_extrapolation`!
    for cap_tok in (
        'B:low_re_heat_share_exceeds_cap(0.06000>0.05)',
        'B:low_re_heat_share_exceeds_limit(0.06000>0.05000)',
    ):
        prefix_cap = deepcopy(prefix_both)
        prefix_cap[2]['condition_eligibility']['C1']['unapproved_rejects'] = [
            cap_tok,
            'design_reject:applicability',
            'optimization_reject:applicability',
            'unapproved_extrapolation:final:B:nu/water/Gyroid:within_margin',
        ]
        d_cap = opt._extract_failure_channels_from_prefix(
            prefix_cap, ('C1',), allow_low_re_corners=True, max_low_re_heat_share=tau,
        )
        assert d_cap['residual_active'] is False

    for high_re_tok in (
        'final B nu/water/Gyroid outside the permitted range',
        'unapproved_nu_re_extrapolation',
    ):
        prefix_high_re = deepcopy(prefix_both)
        prefix_high_re[2]['condition_eligibility']['C1']['unapproved_rejects'] = [
            'B:low_re_heat_share_exceeds_5pct_cap(0.06000>0.05)',
            'design_reject:applicability',
            'optimization_reject:applicability',
            high_re_tok,
            'unapproved_extrapolation:final:B:nu/water/Gyroid:outside_limit',
        ]
        d_high_re = opt._extract_failure_channels_from_prefix(
            prefix_high_re, ('C1',), allow_low_re_corners=True, max_low_re_heat_share=tau,
        )
        assert d_high_re['active_channel_labels'] == ['water_subcooling:C1.B', 'low_re_heat_share:C1.B']
        assert d_high_re['residual_active'] is True and len(d_high_re['residual_failed_x']) == 1

    # 5. Tiny low-Re spread (<= 1e-6), exact share == 0.05, None margin crash, formal sibling + transfer, cross-side reject.
    prefix_tiny = [
        {'status': 'completed', 'x_decision': [0.8, 0.4], 'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.0499998)}},
        {'status': 'completed', 'x_decision': [0.9, 0.4], 'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.0499999)}},
        {
            'status': 'failed', 'failure_kind': 'applicability', 'x_decision': [1.0, 0.4],
            'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.0500001, formal=False, exploration=False, unapproved_rejects=_low_re_reject_tokens('B', 0.0500001))},
        },
    ]
    d_tiny = opt._extract_failure_channels_from_prefix(prefix_tiny, ('C1',), allow_low_re_corners=True, max_low_re_heat_share=tau)
    assert d_tiny['active_channel_labels'] == [] and d_tiny['residual_active'] is True

    prefix_eq = [
        {'status': 'completed', 'x_decision': [0.75, 0.4], 'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.02)}},
        {'status': 'completed', 'x_decision': [0.85, 0.4], 'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.04)}},
        {
            'status': 'failed', 'failure_kind': 'applicability', 'x_decision': [1.0, 0.4],
            'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.05, formal=False, exploration=False, unapproved_rejects=['design_reject:applicability', 'unapproved_extrapolation:B:df_velocity_extrapolated'])},
        },
    ]
    d_eq = opt._extract_failure_channels_from_prefix(prefix_eq, ('C1',), allow_low_re_corners=True, max_low_re_heat_share=tau)
    assert d_eq['active_channel_labels'] == ['low_re_heat_share:C1.B'] and d_eq['residual_active'] is True

    prefix_crash = [
        {'status': 'completed', 'x_decision': [0.75, 0.4], 'condition_eligibility': {'G08': _make_low_re_elig(share_b=0.015), 'G10': _make_low_re_elig(share_b=0.005)}},
        {'status': 'completed', 'x_decision': [0.85, 0.5], 'condition_eligibility': {'G08': _make_low_re_elig(share_b=0.035), 'G10': _make_low_re_elig(share_b=0.012)}},
        {
            'status': 'failed', 'failure_kind': 'other', 'x_decision': [0.95, 0.55],
            'condition_eligibility': {
                'G08': _make_low_re_elig(share_b=0.0258),
                'G10': _make_low_re_elig(share_a=None, share_b=None, formal=False, exploration=False, unapproved_rejects=['solve_failed']),
            },
        },
    ]
    d_crash = opt._extract_failure_channels_from_prefix(prefix_crash, ('G08', 'G10'), allow_low_re_corners=True, max_low_re_heat_share=tau)
    assert d_crash['active_channel_labels'] == ['low_re_heat_share:G08.B', 'low_re_heat_share:G10.B']
    assert len(d_crash['margin_datasets'][('low_re_heat_share', 'G08', 'B')][0]) == 3
    assert len(d_crash['margin_datasets'][('low_re_heat_share', 'G10', 'B')][0]) == 2
    assert d_crash['residual_active'] is True

    prefix_formal_sib = [
        {'status': 'completed', 'x_decision': [0.75, 0.4], 'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.0, formal=True, exploration=False), 'C2': _make_low_re_elig(share_b=0.02, transfer_flags=['A:size_transfer'])}},
        {'status': 'completed', 'x_decision': [0.85, 0.45], 'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.0, formal=True, exploration=False), 'C2': _make_low_re_elig(share_b=0.04, transfer_flags=['A:size_transfer'])}},
        {
            'status': 'failed', 'failure_kind': 'applicability', 'x_decision': [1.05, 0.55],
            'condition_eligibility': {
                'C1': _make_low_re_elig(share_b=0.0, formal=True, exploration=False),
                'C2': _make_low_re_elig(share_b=0.062, formal=False, exploration=False, unapproved_rejects=_low_re_reject_tokens('B', 0.062), transfer_flags=['A:size_transfer']),
            },
        },
    ]
    d_fs = opt._extract_failure_channels_from_prefix(prefix_formal_sib, ('C1', 'C2'), allow_low_re_corners=True, max_low_re_heat_share=tau)
    assert d_fs['active_channel_labels'] == ['low_re_heat_share:C2.B'] and d_fs['residual_active'] is False

    prefix_cross = deepcopy(prefix_formal_sib)
    prefix_cross[2]['condition_eligibility']['C2']['unapproved_rejects'].append('A: low Re heat share exceeds the limit')
    d_cs = opt._extract_failure_channels_from_prefix(prefix_cross, ('C1', 'C2'), allow_low_re_corners=True, max_low_re_heat_share=tau)
    assert d_cs['residual_active'] is True


# ---------------------------------------------------------------------------
# 3. 0-Failure Proactive Water Subcooling + 6th Negative Control + no_fittable_channel (BO)
# ---------------------------------------------------------------------------


def test_pr4d_water_subcooling_proactive_6th_negative_control_and_no_fittable_channel(tmp_path, monkeypatch):
    """Frozen 2D water fixture (0 failures) in both qLogNEHVI & qLogNEI + 6th negative control + no_fittable_channel."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')
    import torch
    from scipy.special import log_ndtr

    cfg = _air_water_3d_config(df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 12.0)]
    space = build_parametric_space(
        conds,
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        port_template='full_open',
        arrangement='cross',
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
    )
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    req_pareto = validate_parametric_requirements({'objective_mode': 'pareto_q_dp', 'conditions': limits}, ('C1',))
    req_vol = validate_parametric_requirements({'objective_mode': 'min_volume', 'conditions': limits}, ('C1',))

    # Frozen 2D smooth water subcooling margin surface: margin(u) = 36.0 - 18.0*(u0 + u1) K.
    # All 5 observed points are COMPLETED (0 failures), with min margin = 6.48 K < 15.0 K -> proactive activation!
    u_ok = np.array([
        [0.15, 0.20],  # margin = 29.7 K
        [0.35, 0.65],  # margin = 18.0 K
        [0.70, 0.30],  # margin = 18.0 K
        [0.72, 0.72],  # margin = 10.08 K (< 15 K -> activates!)
        [0.82, 0.82],  # margin = 6.48 K (> 5 K, still completed!)
    ], dtype=np.float64)
    x_ok = space.lower + u_ok * (space.upper - space.lower)
    y_pareto = np.array([
        [1.04, -0.90],
        [1.14, -0.80],
        [1.16, -0.82],
        [1.26, -0.70],
        [1.30, -0.68],
    ], dtype=np.float64)
    y_vol = np.array([
        [-0.28, -0.04, -0.10, -0.40],
        [-0.23, -0.14, -0.20, -0.45],
        [-0.22, -0.16, -0.18, -0.46],
        [-0.18, -0.26, -0.30, -0.50],
        [-0.16, -0.30, -0.32, -0.52],
    ], dtype=np.float64)

    def _water_margin(u_row: np.ndarray) -> float:
        return float(36.0 - 18.0 * (float(u_row[0]) + float(u_row[1])))

    prefix_water_0fail = [
        {
            'status': 'completed',
            'x_decision': x_r.tolist(),
            'water_subcooling_margin': {'C1': {'A': None, 'B': _make_water_margin_entry(_water_margin(u_r))}},
        }
        for x_r, u_r in zip(x_ok, u_ok, strict=True)
    ]
    pool_u = np.array([
        [0.12, 0.82],
        [0.28, 0.32],
        [0.62, 0.44],
        [0.64, 0.70],  # safe high-gain candidate: margin = 11.88 K > 5 K (P_ok ~ 1.0)
        [0.95, 0.96],  # near-boiling candidate: margin = 1.62 K < 5 K (P_ok << 0.70)
    ], dtype=np.float64)

    def _check_proactive_water(method: str, req: dict, y_mat: np.ndarray, ref_pt: list[float] | None) -> None:
        captured: dict[str, object] = {}
        orig_eval_pool = opt._evaluate_pool_failure_log_prob

        def _spy_eval_pool(margin_models, residual_model, choices_t, *, max_batch_size, p_min=opt.DEFAULT_FAILURE_P_MIN):
            captured['n_margin'] = len(margin_models)
            captured['res'] = residual_model
            with torch.no_grad():
                post = margin_models[0].posterior(choices_t.unsqueeze(-2), observation_noise=True)
                mu = post.mean.squeeze(-1).squeeze(-1).numpy()
                std = np.maximum(np.sqrt(np.maximum(post.variance.squeeze(-1).squeeze(-1).numpy(), 0.0)), 1e-12)
                captured['log_p_scipy'] = np.asarray(log_ndtr(-mu / std), dtype=np.float64)
            return orig_eval_pool(margin_models, residual_model, choices_t, max_batch_size=max_batch_size, p_min=p_min)

        # Boost base_acq at pool_u[4] (+25.0) so unweighted/disabled water model picks idx 4, while proactive water model MUST block idx 4!
        orig_eval_base = opt._eval_base_acq_batched

        def _boost_near_boil(acq_base, X_2d, *, max_batch_size):
            vals = orig_eval_base(acq_base, X_2d, max_batch_size=max_batch_size)
            x_np = X_2d.detach().cpu().numpy()
            boost = np.where(np.max(np.abs(x_np - pool_u[4]), axis=1) < 1e-9, 25.0, 0.0)
            return vals + boost

        with monkeypatch.context() as mp:
            mp.setattr(opt, '_sobol_block_unit', lambda dim, seed, count, skip=0: pool_u[:count].copy())
            mp.setattr(opt, '_evaluate_pool_failure_log_prob', _spy_eval_pool)
            mp.setattr(opt, '_eval_base_acq_batched', _boost_near_boil)
            prop, st = opt._propose_parametric_bo(
                space, x_ok, y_mat, req, ref_pt,
                method=method, q_batch=1, seed=19,
                evaluated_X=x_ok, failed_X=np.empty((0, 2)),
                anchors_X=None,
                history_prefix=prefix_water_0fail,
                condition_ids=('C1',),
                allow_low_re_corners=True,
                max_low_re_heat_share=1.0,
                pool_global=5, pool_local=0, pool_max_global=5,
            )
        assert st['failure_model_active'] is True
        assert st['failure_train_failed'] == 0
        assert st['failure_margin_channels'] == ['water_subcooling:C1.B']
        assert st['failure_residual_active'] is False
        assert st['failure_guard_mode'] == 'floor_active'
        assert captured['n_margin'] == 1 and captured['res'] is None
        lp_s = captured['log_p_scipy']
        assert float(math.exp(float(lp_s[4]))) < 0.50  # near-boiling candidate strongly suppressed below p_min=0.70
        assert float(math.exp(float(lp_s[3]))) > 0.90  # safe candidate stays above p_min
        assert not np.allclose(prop[0], space.lower + pool_u[4] * (space.upper - space.lower), atol=1e-9)
        assert st['selected_log_p_usable'][0] >= math.log(0.70)

    modes = (
        ('qlognehvi', req_pareto, y_pareto, [0.95, -1.05]),
        ('qlognei', req_vol, y_vol, None),
    )
    # Positive run in BOTH modes.
    for method, req, y_mat, ref_pt in modes:
        _check_proactive_water(method, req, y_mat, ref_pt)

    # 6th Negative Control: silently disabling 0-failure proactive water activation MUST fail BOTH modes!
    real_extract = opt._extract_failure_channels_from_prefix

    def _disable_proactive_water(history_prefix, condition_ids, **kwargs):
        d = real_extract(history_prefix, condition_ids, **kwargs)
        if d['n_failed'] == 0:
            return {
                'trigger_active': False, 'water_trigger_active': False,
                'active_channel_keys': [], 'active_channel_labels': [],
                'margin_datasets': {}, 'residual_active': False,
                'residual_failed_x': [], 'non_residual_x': [], 'n_failed': 0,
            }
        return d

    with monkeypatch.context() as mp:
        mp.setattr(opt, '_extract_failure_channels_from_prefix', _disable_proactive_water)
        for method, req, y_mat, ref_pt in modes:
            with pytest.raises(AssertionError):
                _check_proactive_water(method, req, y_mat, ref_pt)

    # End-to-end BO roundtrip for `no_fittable_channel` (0 failures, constant 10.0 K water margin -> falls through to optimize_acqf_discrete!).
    def _handler_flat_water(index, batch_conds, root, kw):
        return _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {
                'Q_cold': 72000.0 + 10000.0 * c.geometry.L_dom_m,
                'dP_A': 11000.0 + 3000.0 * c.geometry.L_dom_m / c.geometry.H_dom_m,
                'dP_B': 5500.0 + 1000.0 * c.geometry.H_dom_m,
            },
            water_margin_fn=lambda cid, c, ma, mb: {'A': None, 'B': _make_water_margin_entry(10.0, stage=None)},
        )

    _patch_fake_compact_batch(monkeypatch, _handler_flat_water)
    nf_dir = tmp_path / 'bo_no_fittable_water'
    nf_rep = opt.run_parametric_optimization(
        conds,
        output_dir=nf_dir,
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        method='qlognehvi',
        n_init=3,
        n_iter=2,
        seed=7,
        workers=1,
    )
    assert nf_rep['status'] == 'completed'
    assert nf_rep['failure_model_summary']['trigger_active_iterations'] == 2
    assert nf_rep['failure_model_summary']['active_iterations'] == 0
    assert nf_rep['failure_model_summary']['no_fittable_channel_iterations'] == 2
    for prop in nf_rep['proposals']:
        assert prop['failure_model_active'] is False
        assert prop['failure_guard_mode'] == 'no_fittable_channel'
        assert prop['acq_values'] == prop['base_acq_values']
        assert prop['selected_p_usable'] is None and prop['pool_p_usable_summary'] is None
    opt.validate_completed_parametric_archive(nf_dir)


# ---------------------------------------------------------------------------
# 4. Frozen boundary, S4b residual architecture, RNG isolation & transition resume (ported 0bd604d4)
# ---------------------------------------------------------------------------


def test_pr4d_usability_gp_frozen_boundary_and_rng_isolation(tmp_path, monkeypatch):
    """8-pt margin fixture, S4b residual architecture, crash neighbor, RNG isolation, and transition resume parity."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')
    import torch
    from scipy.stats import norm
    from gpytorch.constraints import GreaterThan, Interval
    from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
    from gpytorch.likelihoods import GaussianLikelihood
    from gpytorch.means import ConstantMean
    from gpytorch.priors import GammaPrior, LogNormalPrior

    u_train_8 = np.array([
        [0.10, 0.10], [0.10, 0.90], [0.90, 0.10], [0.90, 0.90],
        [0.25, 0.35], [0.40, 0.65], [0.50, 0.25], [0.70, 0.70],
    ], dtype=np.float64)
    shares_8 = 0.015 + 0.055 * u_train_8[:, 0] + 0.015 * u_train_8[:, 1]
    tau = 0.05

    prefix_8 = []
    for u_row, sh in zip(u_train_8, shares_8, strict=True):
        is_fail = bool(sh > tau)
        prefix_8.append({
            'status': 'failed' if is_fail else 'completed',
            'failure_kind': 'applicability' if is_fail else None,
            'x_decision': u_row.tolist(),
            'condition_eligibility': {
                'C1': _make_low_re_elig(
                    share_a=0.0, share_b=float(sh), formal=False, exploration=not is_fail,
                    unapproved_rejects=_low_re_reject_tokens('B', float(sh)) if is_fail else [],
                )
            },
        })
    decomp_8 = opt._extract_failure_channels_from_prefix(
        prefix_8, ('C1',), allow_low_re_corners=True, max_low_re_heat_share=tau,
    )
    assert decomp_8['active_channel_labels'] == ['low_re_heat_share:C1.B']
    assert decomp_8['residual_active'] is False

    margin_m = opt._fit_margin_gp(
        torch.as_tensor(u_train_8, dtype=torch.float64),
        torch.as_tensor((shares_8 - tau).reshape(-1, 1), dtype=torch.float64),
        seed=17, channel_index=0,
    )
    assert isinstance(margin_m.mean_module, ConstantMean)
    assert isinstance(margin_m.covar_module, RBFKernel) and margin_m.covar_module.ard_num_dims == 2
    p_safe = float(torch.exp(opt._margin_log_prob(margin_m, torch.tensor([[[0.15, 0.20]]], dtype=torch.float64))).item())
    p_fail = float(torch.exp(opt._margin_log_prob(margin_m, torch.tensor([[[0.88, 0.85]]], dtype=torch.float64))).item())
    assert p_safe >= 0.90 and p_fail <= 0.10

    # Channel 2 S4b exact architecture, priors, constraints, and torch.special.log_ndtr accuracy.
    X_ok_u = torch.tensor([
        [0.05, 0.20, 0.25, 0.30], [0.12, 0.45, 0.40, 0.55], [0.20, 0.70, 0.65, 0.40],
        [0.10, 0.80, 0.85, 0.70], [0.35, 0.30, 0.50, 0.60], [0.15, 0.60, 0.90, 0.85],
        [0.04, 0.94, 0.94, 0.92],
    ], dtype=torch.float64)
    X_fail_u = torch.tensor([
        [0.85, 0.30, 0.40, 0.20], [0.92, 0.55, 0.50, 0.35], [0.78, 0.75, 0.60, 0.50],
        [0.88, 0.85, 0.70, 0.25], [0.0977, 0.94, 0.94, 0.92], [0.11, 0.92, 0.96, 0.90],
        [0.10, 0.97, 0.91, 0.95],
    ], dtype=torch.float64)
    fail_model = opt._fit_usability_gp(X_ok_u, X_fail_u, seed=17)
    assert isinstance(fail_model.mean_module, ConstantMean)
    assert isinstance(fail_model.covar_module, ScaleKernel)
    assert isinstance(fail_model.covar_module.base_kernel, MaternKernel)
    assert fail_model.covar_module.base_kernel.nu == 2.5
    assert fail_model.covar_module.base_kernel.ard_num_dims == 4
    ls_c = fail_model.covar_module.base_kernel.raw_lengthscale_constraint
    assert isinstance(ls_c, GreaterThan) and float(ls_c.lower_bound) == pytest.approx(0.15)
    assert ls_c._transform is None and float(ls_c.initial_value) == pytest.approx(0.35)
    assert isinstance(fail_model.covar_module.base_kernel.lengthscale_prior, GammaPrior)
    assert isinstance(fail_model.covar_module.outputscale_prior, GammaPrior)
    assert isinstance(fail_model.likelihood, GaussianLikelihood)
    noise_c = fail_model.likelihood.noise_covar.raw_noise_constraint
    assert isinstance(noise_c, Interval) and float(noise_c.lower_bound) == pytest.approx(1e-4)
    assert float(noise_c.upper_bound) == pytest.approx(0.05) and noise_c._transform is None
    assert float(noise_c.initial_value) == pytest.approx(min(float(LogNormalPrior(-4.0, 1.0).mode), 0.02))
    z_01 = float(norm.ppf(0.1))
    dummy_m = type('_M', (), {
        'posterior': lambda self, X, observation_noise=False: type(
            '_P', (), {'mean': torch.full((X.shape[0], X.shape[1], 1), 0.5 + z_01, dtype=torch.float64), 'variance': torch.ones((X.shape[0], X.shape[1], 1), dtype=torch.float64)}
        )()
    })()
    assert float(opt._usability_log_prob(dummy_m, torch.zeros((1, 1, 2), dtype=torch.float64)).item()) == pytest.approx(math.log(0.1), rel=0.0, abs=1e-12)

    # RNG isolation on BOTH Channel 1 and Channel 2.
    import botorch.fit as botorch_fit

    cfg = _air_3d_config()
    space2 = build_parametric_space(
        [('C1', cfg, 0.877528, 1.211560)],
        variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        port_template='full_open', arrangement='cross',
        allow_low_re_corners=True, max_low_re_heat_share=0.05,
    )
    req2 = validate_parametric_requirements(
        {'objective_mode': 'pareto_q_dp', 'conditions': {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}},
        ('C1',),
    )
    u_ok_2d = np.array([[0.15, 0.20], [0.20, 0.80], [0.50, 0.50], [0.65, 0.35]], dtype=np.float64)
    u_fail_2d = np.array([[0.85, 0.85], [0.40, 0.30]], dtype=np.float64)
    x_ok_2d = space2.lower + u_ok_2d * (space2.upper - space2.lower)
    x_fail_2d = space2.lower + u_fail_2d * (space2.upper - space2.lower)
    y_ok_2d = np.array([[1.05, -0.80], [1.10, -0.75], [1.30, -0.60], [1.15, -0.70]], dtype=np.float64)
    prefix_iso = [
        {'status': 'completed', 'x_decision': x_ok_2d[i].tolist(), 'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.015 + 0.03 * float(u_ok_2d[i, 0]))}}
        for i in range(4)
    ] + [
        {'status': 'failed', 'failure_kind': 'applicability', 'x_decision': x_fail_2d[0].tolist(), 'condition_eligibility': {'C1': _make_low_re_elig(share_b=0.065, formal=False, exploration=False, unapproved_rejects=_low_re_reject_tokens('B', 0.065))}},
        {'status': 'failed', 'failure_kind': 'other', 'x_decision': x_fail_2d[1].tolist(), 'condition_eligibility': {'C1': _make_low_re_elig(share_a=None, share_b=None, formal=False, exploration=False, unapproved_rejects=['solve_failed'])}},
    ]

    probe_choices = torch.tensor([[0.10, 0.15], [0.25, 0.40], [0.70, 0.30], [0.85, 0.70]], dtype=torch.float64)
    captured_unw: dict[str, torch.Tensor] = {}
    captured_aw: dict[str, torch.Tensor] = {}
    orig_checked = opt._make_checked_base_acquisition
    orig_guarded = opt._select_guarded_discrete_candidates
    real_fit_mll = botorch_fit.fit_gpytorch_mll

    def _spy_checked(base_acq):
        with torch.no_grad():
            captured_unw['x_baseline'] = base_acq.X_baseline.detach().clone()
            captured_unw['scores'] = base_acq(probe_choices.unsqueeze(-2)).detach().clone()
        return orig_checked(base_acq)

    def _spy_guarded(base_acq, choices_t, log_p_np, **kwargs):
        with torch.no_grad():
            captured_aw['x_baseline'] = base_acq.X_baseline.detach().clone()
            captured_aw['scores'] = base_acq(probe_choices.unsqueeze(-2)).detach().clone()
        return orig_guarded(base_acq, choices_t, log_p_np, **kwargs)

    fit_calls = [0]

    def _fit_mll_extra_rng(mll, *args, **kwargs):
        fit_calls[0] += 1
        if fit_calls[0] in (2, 3):
            _ = torch.rand(1024, dtype=torch.float64)
        return real_fit_mll(mll, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(opt, '_make_checked_base_acquisition', _spy_checked)
        _, stats_unw = opt._propose_parametric_bo(
            space2, x_ok_2d, y_ok_2d, req2, [0.95, -1.05],
            method='qlognehvi', q_batch=1, seed=17,
            evaluated_X=x_ok_2d, failed_X=np.empty((0, 2)),
            anchors_X=x_ok_2d[:2], pool_global=128, pool_local=32, pool_max_global=256,
        )
    assert stats_unw['failure_model_active'] is False

    with monkeypatch.context() as mp:
        mp.setattr(botorch_fit, 'fit_gpytorch_mll', _fit_mll_extra_rng)
        mp.setattr(opt, '_select_guarded_discrete_candidates', _spy_guarded)
        _, stats_iso = opt._propose_parametric_bo(
            space2, x_ok_2d, y_ok_2d, req2, [0.95, -1.05],
            method='qlognehvi', q_batch=1, seed=17,
            evaluated_X=np.vstack((x_ok_2d, x_fail_2d)), failed_X=x_fail_2d,
            anchors_X=x_ok_2d[:2], history_prefix=prefix_iso, condition_ids=('C1',),
            allow_low_re_corners=True, max_low_re_heat_share=0.05,
            pool_global=128, pool_local=32, pool_max_global=256,
        )
    assert stats_iso['failure_model_active'] is True
    assert stats_iso['failure_margin_channels'] == ['low_re_heat_share:C1.B']
    assert stats_iso['failure_residual_active'] is True and fit_calls[0] == 3
    assert torch.equal(captured_aw['x_baseline'], captured_unw['x_baseline'])
    assert torch.equal(captured_aw['scores'], captured_unw['scores'])


# ---------------------------------------------------------------------------
# 5. Mechanism hard gate & 5 ported 0bd604d4 negative controls (BOTH modes)
# ---------------------------------------------------------------------------


def test_pr4d_mechanism_hard_gate_and_5_negative_controls(monkeypatch):
    """Decoupled 6-pt pool check, exact log(0.70)/nextafter boundary, and all 5 mutation controls in both modes."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')
    import torch
    from scipy.special import log_ndtr

    cfg = _air_3d_config(df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    space = build_parametric_space(
        conds, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        port_template='full_open', arrangement='cross',
        allow_low_re_corners=True, max_low_re_heat_share=0.05,
    )
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    req_pareto = validate_parametric_requirements({'objective_mode': 'pareto_q_dp', 'conditions': limits}, ('C1',))
    req_vol = validate_parametric_requirements({'objective_mode': 'min_volume', 'conditions': limits}, ('C1',))

    u_ok = np.array([[0.15, 0.20], [0.35, 0.65], [0.70, 0.30], [0.72, 0.72]], dtype=np.float64)
    u_fail = np.array([[0.90, 0.90], [0.86, 0.92]], dtype=np.float64)
    x_ok = space.lower + u_ok * (space.upper - space.lower)
    x_fail = space.lower + u_fail * (space.upper - space.lower)
    y_pareto = np.array([[1.04, -0.90], [1.14, -0.80], [1.16, -0.82], [1.26, -0.70]], dtype=np.float64)
    y_vol = np.array([
        [-0.28, -0.04, -0.10, -0.40], [-0.23, -0.14, -0.20, -0.45],
        [-0.22, -0.16, -0.18, -0.46], [-0.18, -0.26, -0.30, -0.50],
    ], dtype=np.float64)
    pool6_u = np.array([
        [0.12, 0.82], [0.28, 0.32], [0.62, 0.44], [0.82, 0.24],
        [0.62, 0.72],  # safe boundary candidate (share=0.0435)
        [0.85, 0.86],  # near-failure candidate (share=0.05275)
    ], dtype=np.float64)

    def _share_pool6(u_row: np.ndarray) -> float:
        return float(0.010 + 0.025 * (float(u_row[0]) + float(u_row[1])))

    prefix_pool6 = [
        {'status': 'completed', 'x_decision': x_r.tolist(), 'condition_eligibility': {'C1': _make_low_re_elig(share_b=_share_pool6(u_r), formal=False, exploration=True)}}
        for x_r, u_r in zip(x_ok, u_ok, strict=True)
    ] + [
        {
            'status': 'failed', 'failure_kind': 'applicability', 'x_decision': x_r.tolist(),
            'condition_eligibility': {'C1': _make_low_re_elig(share_b=_share_pool6(u_r), formal=False, exploration=False, unapproved_rejects=_low_re_reject_tokens('B', _share_pool6(u_r)))},
        }
        for x_r, u_r in zip(x_fail, u_fail, strict=True)
    ]

    def _run_pool_mechanism_check_for_mode(method, req, y_mat, ref_pt, *, drop_failures: bool = False):
        captured_unw: dict[str, object] = {}
        captured_aw: dict[str, object] = {}
        orig_checked = opt._make_checked_base_acquisition
        orig_select = opt._select_guarded_discrete_candidates
        orig_eval_pool = opt._evaluate_pool_failure_log_prob

        def _spy_checked(base_acq):
            choices_t = torch.as_tensor(pool6_u, dtype=torch.float64)
            with torch.no_grad():
                captured_unw['base_scores'] = base_acq(choices_t.unsqueeze(-2)).detach().clone()
                captured_unw['train_X'] = base_acq.model.train_inputs[0].detach().clone()
                captured_unw['X_baseline'] = base_acq.X_baseline.detach().clone()
            return orig_checked(base_acq)

        def _spy_eval_pool(margin_models, residual_model, choices_t, *, max_batch_size, p_min=opt.DEFAULT_FAILURE_P_MIN):
            captured_aw['n_margin'] = len(margin_models)
            captured_aw['res'] = residual_model
            if margin_models:
                with torch.no_grad():
                    post = margin_models[0].posterior(choices_t.unsqueeze(-2), observation_noise=True)
                    mu = post.mean.squeeze(-1).squeeze(-1).numpy()
                    std = np.maximum(np.sqrt(np.maximum(post.variance.squeeze(-1).squeeze(-1).numpy(), 0.0)), 1e-12)
                    captured_aw['log_p_scipy'] = np.asarray(log_ndtr(-mu / std), dtype=np.float64)
            return orig_eval_pool(margin_models, residual_model, choices_t, max_batch_size=max_batch_size, p_min=p_min)

        def _spy_select(base_acq, choices_t, log_p_np, **kwargs):
            with torch.no_grad():
                captured_aw['base_scores'] = base_acq(choices_t.unsqueeze(-2)).detach().clone()
                captured_aw['train_X'] = base_acq.model.train_inputs[0].detach().clone()
                captured_aw['X_baseline'] = base_acq.X_baseline.detach().clone()
                captured_aw['log_p_runtime'] = log_p_np.copy()
            return orig_select(base_acq, choices_t, log_p_np, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(opt, '_sobol_block_unit', lambda dim, seed, count, skip=0: pool6_u[:count].copy())
            mp.setattr(opt, '_make_checked_base_acquisition', _spy_checked)
            prop_unw, st_unw = opt._propose_parametric_bo(
                space, x_ok, y_mat, req, ref_pt,
                method=method, q_batch=1, seed=19,
                evaluated_X=x_ok, failed_X=np.empty((0, 2)),
                anchors_X=None, pool_global=6, pool_local=0, pool_max_global=6,
            )
        assert st_unw['failure_model_active'] is False and int(torch.argmax(captured_unw['base_scores']).item()) == 5
        np.testing.assert_allclose(prop_unw[0], space.lower + pool6_u[5] * (space.upper - space.lower), atol=1e-12)

        fail_arg = np.empty((0, 2)) if drop_failures else x_fail
        eval_arg = x_ok if drop_failures else np.vstack((x_ok, x_fail))
        pref_arg = prefix_pool6[:4] if drop_failures else prefix_pool6
        with monkeypatch.context() as mp:
            mp.setattr(opt, '_sobol_block_unit', lambda dim, seed, count, skip=0: pool6_u[:count].copy())
            mp.setattr(opt, '_evaluate_pool_failure_log_prob', _spy_eval_pool)
            mp.setattr(opt, '_select_guarded_discrete_candidates', _spy_select)
            prop_aw, st_aw = opt._propose_parametric_bo(
                space, x_ok, y_mat, req, ref_pt,
                method=method, q_batch=1, seed=19,
                evaluated_X=eval_arg, failed_X=fail_arg,
                anchors_X=None, history_prefix=pref_arg, condition_ids=('C1',),
                allow_low_re_corners=True, max_low_re_heat_share=0.05,
                pool_global=6, pool_local=0, pool_max_global=6,
            )
        assert st_aw['failure_model_active'] is True
        assert st_aw['failure_margin_channels'] == ['low_re_heat_share:C1.B']
        assert st_aw['failure_residual_active'] is False and st_aw['failure_guard_mode'] == 'floor_active'
        assert torch.equal(captured_aw['base_scores'], captured_unw['base_scores'])
        lp_scipy = captured_aw['log_p_scipy']
        np.testing.assert_allclose(captured_aw['log_p_runtime'], lp_scipy, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(prop_aw[0], space.lower + pool6_u[4] * (space.upper - space.lower), atol=1e-12)
        base_np = captured_aw['base_scores'].numpy()
        assert st_aw['acq_values'][0] == pytest.approx(float(base_np[4] + lp_scipy[4]), rel=0.0, abs=1e-12)

    class _FixedTwoBaseAcq:
        def __init__(self, scores: tuple[float, float]):
            self._scores = scores
            self._pending = None

        @property
        def X_pending(self):
            return self._pending

        def set_X_pending(self, X_pending=None):
            self._pending = X_pending

        def __call__(self, X):
            return torch.where(
                X[:, 0, 0] > 0.5,
                torch.full((X.shape[0],), self._scores[1], dtype=torch.float64),
                torch.full((X.shape[0],), self._scores[0], dtype=torch.float64),
            )

    two_choices = torch.tensor([[0.2, 0.5], [0.8, 0.5]], dtype=torch.float64)

    def _run_two_candidate_guard_cases(*, p_min_override: float | None = None):
        pm = opt.DEFAULT_FAILURE_P_MIN if p_min_override is None else p_min_override
        r1 = opt._select_guarded_discrete_candidates(
            _FixedTwoBaseAcq((-1.0, -4.0)), two_choices, np.array([math.log(0.10), math.log(0.90)]), q_batch=1, p_min=pm,
        )
        assert r1['selected_indices'] == [1] and r1['guard_mode'] == 'floor_active'
        lp_2 = np.array([math.log(0.72), math.log(0.95)])
        assert opt._select_guarded_discrete_candidates(_FixedTwoBaseAcq((-1.0, -1.2)), two_choices, lp_2, q_batch=1, p_min=pm)['selected_indices'] == [1]
        assert opt._select_guarded_discrete_candidates(_FixedTwoBaseAcq((-1.0, -2.0)), two_choices, lp_2, q_batch=1, p_min=pm)['selected_indices'] == [0]
        r3 = opt._select_guarded_discrete_candidates(
            _FixedTwoBaseAcq((-1.0, -4.0)), two_choices, np.array([math.log(0.10), math.log(0.40)]), q_batch=1, p_min=pm,
        )
        assert r3['selected_indices'] == [1] and r3['guard_mode'] == 'feasibility_first_fallback' and r3['pool_safe_count'] == 0
        # Exact float64 boundary == log(0.70) and nextafter.
        lp_eq = math.log(0.70)
        lp_lo = math.nextafter(lp_eq, -math.inf)
        lp_hi = math.nextafter(lp_eq, math.inf)
        assert opt._select_guarded_discrete_candidates(_FixedTwoBaseAcq((-10.0, -1.0)), two_choices, np.array([lp_eq, math.log(0.10)]), q_batch=1, p_min=pm)['guard_mode'] == 'floor_active'
        assert opt._select_guarded_discrete_candidates(_FixedTwoBaseAcq((-10.0, -1.0)), two_choices, np.array([lp_lo, math.log(0.10)]), q_batch=1, p_min=pm)['guard_mode'] == 'feasibility_first_fallback'
        assert opt._select_guarded_discrete_candidates(_FixedTwoBaseAcq((-1.0, -10.0)), two_choices, np.array([lp_lo, lp_hi]), q_batch=1, p_min=pm)['selected_indices'] == [1]

    def _run_override_guard_bo_check(method, req, y_mat, ref_pt):
        two_u = np.array([pool6_u[5], pool6_u[4]], dtype=np.float64)
        orig_eval_base = opt._eval_base_acq_batched

        def _boosted(acq_base, X_2d, *, max_batch_size):
            vals = orig_eval_base(acq_base, X_2d, max_batch_size=max_batch_size)
            x_np = X_2d.detach().cpu().numpy()
            return vals + np.where(np.max(np.abs(x_np - pool6_u[5]), axis=1) < 1e-9, 20.0, 0.0)

        with monkeypatch.context() as mp:
            mp.setattr(opt, '_sobol_block_unit', lambda dim, seed, count, skip=0: two_u[:count].copy())
            mp.setattr(opt, '_eval_base_acq_batched', _boosted)
            prop_g, st_g = opt._propose_parametric_bo(
                space, x_ok, y_mat, req, ref_pt,
                method=method, q_batch=1, seed=19,
                evaluated_X=np.vstack((x_ok, x_fail)), failed_X=x_fail,
                anchors_X=None, history_prefix=prefix_pool6, condition_ids=('C1',),
                allow_low_re_corners=True, max_low_re_heat_share=0.05,
                pool_global=2, pool_local=0, pool_max_global=2,
            )
        assert st_g['failure_guard_mode'] == 'floor_active'
        np.testing.assert_allclose(prop_g[0], space.lower + pool6_u[4] * (space.upper - space.lower), atol=1e-12)

    modes = (('qlognehvi', req_pareto, y_pareto, [0.95, -1.05]), ('qlognei', req_vol, y_vol, None))
    for method, req, y_mat, ref_pt in modes:
        _run_pool_mechanism_check_for_mode(method, req, y_mat, ref_pt, drop_failures=False)
        _run_override_guard_bo_check(method, req, y_mat, ref_pt)
    _run_two_candidate_guard_cases()

    # 5 Negative Controls (ported 0bd604d4) — EVERY mutation MUST break BOTH modes!
    real_combined = opt._combined_failure_log_prob

    # Control 1: removed weight (log_p -> 0).
    with monkeypatch.context() as mp:
        mp.setattr(opt, '_combined_failure_log_prob', lambda mm, rm, X: torch.zeros(X.shape[0], dtype=torch.float64))
        for method, req, y_mat, ref_pt in modes:
            with pytest.raises(AssertionError):
                _run_pool_mechanism_check_for_mode(method, req, y_mat, ref_pt)

    # Control 2: inverted weight (log_p -> -log_p).
    with monkeypatch.context() as mp:
        mp.setattr(opt, '_combined_failure_log_prob', lambda mm, rm, X: -real_combined(mm, rm, X))
        for method, req, y_mat, ref_pt in modes:
            with pytest.raises((AssertionError, ValueError)):
                _run_pool_mechanism_check_for_mode(method, req, y_mat, ref_pt)

    # Control 3: missing failure point.
    for method, req, y_mat, ref_pt in modes:
        with pytest.raises(AssertionError):
            _run_pool_mechanism_check_for_mode(method, req, y_mat, ref_pt, drop_failures=True)

    # Control 4: disabled p_min guard (p_min -> 1e-12).
    with pytest.raises(AssertionError):
        _run_two_candidate_guard_cases(p_min_override=1e-12)
    with monkeypatch.context() as mp:
        mp.setattr(opt, 'DEFAULT_FAILURE_P_MIN', 1e-12)
        for method, req, y_mat, ref_pt in modes:
            with pytest.raises(AssertionError):
                _run_override_guard_bo_check(method, req, y_mat, ref_pt)

    # Control 5: masked continuous margin channel.
    real_extract = opt._extract_failure_channels_from_prefix

    def _masked_extract(history_prefix, condition_ids, **kwargs):
        kw = dict(kwargs)
        kw['allow_low_re_corners'] = False
        return real_extract(history_prefix, condition_ids, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(opt, '_extract_failure_channels_from_prefix', _masked_extract)
        for method, req, y_mat, ref_pt in modes:
            with pytest.raises(AssertionError):
                _run_pool_mechanism_check_for_mode(method, req, y_mat, ref_pt)


# ---------------------------------------------------------------------------
# 6. Synthetic edge cases, q=2 (k>=2, 1, 0), deep underflow, non-finite & ModelFittingError
# ---------------------------------------------------------------------------


def test_pr4d_synthetic_edge_cases_q2_chunking_deep_underflow_and_nonfinite_guards(tmp_path, monkeypatch):
    """Exact radius 0.02, 0 feasible, deep z<=-40 underflow, q=2 k>=2/1/0 + X_pending, real qLogNEHVI q=2, non-finite, ModelFittingError."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')
    import torch
    from botorch.exceptions.errors import ModelFittingError
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.sampling.normal import SobolQMCNormalSampler
    from gpytorch.mlls import ExactMarginalLogLikelihood

    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    space = build_parametric_space(
        conds, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        port_template='full_open', arrangement='cross',
        allow_low_re_corners=True, max_low_re_heat_share=0.05,
    )
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    req_pareto = validate_parametric_requirements({'objective_mode': 'pareto_q_dp', 'conditions': limits}, ('C1',))

    # 1. Exact radius 0.02 excluded, 0.02+1e-9 kept; 0 performance-feasible usable points.
    u_ok = np.array([[0.20, 0.25], [0.80, 0.75], [0.25, 0.75]], dtype=np.float64)
    u_fail = np.array([[0.0, 0.50]], dtype=np.float64)
    x_ok = space.lower + u_ok * (space.upper - space.lower)
    x_fail = space.lower + u_fail * (space.upper - space.lower)
    y_ok = np.array([[1.10, -0.75], [1.25, -0.65], [1.15, -0.70]], dtype=np.float64)
    fixed_u = np.array([[0.02, 0.50], [0.02 + 1e-9, 0.50], [0.85, 0.85]], dtype=np.float64)
    with monkeypatch.context() as mp:
        mp.setattr(opt, '_sobol_block_unit', lambda dim, seed, count, skip=0: fixed_u[:count].copy())
        prop, stats = opt._propose_parametric_bo(
            space, x_ok, y_ok, req_pareto, [0.95, -1.05],
            method='qlognehvi', q_batch=1, seed=7,
            evaluated_X=np.vstack((x_ok, x_fail)), failed_X=x_fail,
            anchors_X=None, pool_global=3, pool_local=0, pool_max_global=3,
        )
    assert stats['excluded_failure_radius'] == 1 and stats['pool_feasible'] == 2 and stats['failure_model_active'] is True

    # 2. Deep underflow z <= -40 -> exp(log_p) == 0.0 across entire pool -> fallback still ranks by exact log_p!
    class _DeepFail:
        def posterior(self, X, observation_noise=False):
            mean = 0.0 + 0.10 * X[..., 0:1]
            return type('_P', (), {'mean': mean, 'variance': torch.full_like(mean, 1e-4)})()

    deep_u = np.array([[0.10, 0.50], [0.50, 0.50], [0.99, 0.50]], dtype=np.float64)
    with monkeypatch.context() as mp:
        mp.setattr(opt, '_fit_usability_gp', lambda ok_t, fail_t, *, seed: _DeepFail())
        mp.setattr(opt, '_sobol_block_unit', lambda dim, seed, count, skip=0: deep_u[:count].copy())
        prop_deep, st_deep = opt._propose_parametric_bo(
            space, x_ok, y_ok, req_pareto, [0.95, -1.05],
            method='qlognehvi', q_batch=1, seed=11,
            evaluated_X=np.vstack((x_ok, x_fail)), failed_X=x_fail,
            anchors_X=None, pool_global=3, pool_local=0, pool_max_global=3,
        )
    assert st_deep['failure_guard_mode'] == 'feasibility_first_fallback'
    assert st_deep['pool_p_usable_summary']['max'] == 0.0 and st_deep['pool_p_usable_summary']['max_log_p'] < -750.0
    np.testing.assert_allclose(prop_deep[0], space.lower + deep_u[2] * (space.upper - space.lower), atol=1e-12)

    # 3. Real BoTorch qLogNEHVI q=2 across k>=2, k==1, k==0 vs fresh single-use reference qLogNEHVI.
    tx = torch.tensor([[0.20, 0.25], [0.80, 0.75], [0.25, 0.75]], dtype=torch.float64)
    ty = torch.tensor([[1.10, -0.75], [1.25, -0.65], [1.15, -0.70]], dtype=torch.float64)
    pool6 = torch.tensor([
        [0.10, 0.80], [0.30, 0.20], [0.55, 0.55], [0.80, 0.20], [0.65, 0.75], [0.45, 0.45],
    ], dtype=torch.float64)

    def _fresh_qlognehvi():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            m = SingleTaskGP(tx, ty, outcome_transform=Standardize(m=2))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(m.likelihood, m))
            sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]), seed=9)
            return qLogNoisyExpectedHypervolumeImprovement(
                model=m, ref_point=[0.95, -1.05], X_baseline=tx, sampler=sampler,
                objective=IdentityMCMultiOutputObjective(outcomes=[0, 1]),
                constraints=[lambda Z: 1.0 - Z[..., 0], lambda Z: -Z[..., 1] - 1.0],
                prune_baseline=True,
            )

    for lp_vec, exp_mode, exp_k in (
        (np.array([math.log(0.90), math.log(0.85), math.log(0.80), math.log(0.20), math.log(0.15), math.log(0.10)]), 'floor_active', 3),
        (np.array([math.log(0.10), math.log(0.85), math.log(0.45), math.log(0.40), math.log(0.20), math.log(0.15)]), 'feasibility_first_fallback', 1),
        (np.array([math.log(0.10), math.log(0.55), math.log(0.45), math.log(0.40), math.log(0.20), math.log(0.15)]), 'feasibility_first_fallback', 0),
    ):
        acq_live = _fresh_qlognehvi()
        res_live = opt._select_guarded_discrete_candidates(acq_live, pool6, lp_vec, q_batch=2, p_min=0.70, max_batch_size=4)
        assert res_live['guard_mode'] == exp_mode and res_live['pool_safe_count'] == exp_k and acq_live.X_pending is None
        acq_ref = _fresh_qlognehvi()
        idx0, idx1 = res_live['selected_indices']
        with torch.no_grad():
            b0_ref = float(acq_ref(pool6[idx0 : idx0 + 1].unsqueeze(-2)).item())
            acq_ref.set_X_pending(pool6[idx0 : idx0 + 1])
            b1_ref = float(acq_ref(pool6[idx1 : idx1 + 1].unsqueeze(-2)).item())
        assert res_live['base_acq_values'][0] == pytest.approx(b0_ref, rel=0.0, abs=1e-12)
        assert res_live['base_acq_values'][1] == pytest.approx(b1_ref, rel=0.0, abs=1e-12)

    # 4. Non-finite guard and ModelFittingError -> fatal_error, blocks resume.
    class _BadPost:
        def posterior(self, X, observation_noise=False):
            m = torch.full((X.shape[0], X.shape[1], 1), float('nan'), dtype=torch.float64)
            return type('_P', (), {'mean': m, 'variance': torch.full_like(m, 0.01)})()

    with monkeypatch.context() as mp:
        mp.setattr(opt, '_fit_usability_gp', lambda ok_t, fail_t, *, seed: _BadPost())
        with pytest.raises(ValueError, match='non-finite'):
            opt._propose_parametric_bo(
                space, x_ok, y_ok, req_pareto, [0.95, -1.05],
                method='qlognehvi', q_batch=1, seed=13,
                evaluated_X=np.vstack((x_ok, x_fail)), failed_X=x_fail,
                anchors_X=None, pool_global=16, pool_local=0, pool_max_global=16,
            )

    def _handler_fit_err(index, batch_conds, root, kw):
        if index == 2:
            return _failed_batch_result(batch_conds, failure_kind='not_converged', reason='physical fail')
        return _completed_batch_result(
            batch_conds, lambda cid, c, ma, mb: {'Q_cold': 75000.0 + 3000.0 * index, 'dP_A': 12000.0, 'dP_B': 6000.0},
        )

    with monkeypatch.context() as mp:
        _patch_fake_compact_batch(mp, _handler_fit_err)
        mp.setattr(opt, '_fit_usability_gp', lambda *a, **k: (_ for _ in ()).throw(ModelFittingError('sim fail')))
        fit_dir = tmp_path / 'fit_err_dir'
        with pytest.raises(ModelFittingError):
            opt.run_parametric_optimization(
                conds, output_dir=fit_dir, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
                parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
                method='qlognehvi', n_init=3, n_iter=1, seed=7, workers=1,
            )
        saved = json.loads((fit_dir / 'optimization.json').read_text(encoding='utf-8'))
        assert saved['status'] == 'failed' and saved['stop_reason'] == 'fatal_error'
        with pytest.raises(ValueError, match='fatal'):
            opt.resume_parametric_optimization(fit_dir / 'optimization.json', output_dir=tmp_path / 'fit_err_res', workers=1)


# ---------------------------------------------------------------------------
# 7. Strict archive validation, pre-4d/v1/v2/old-Sobol rejection, read-only legacy check
# ---------------------------------------------------------------------------


def test_pr4d_resume_repeat_tamper_and_readonly_legacy_archive(tmp_path, monkeypatch):
    """Pause/resume parity, strict gp_failure_handling_v1 tampers, pre-4d/v1/v2/old-Sobol rejection, allow_pre_4d_archive."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')

    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    req = {'objective_mode': 'pareto_q_dp', 'conditions': limits}

    def _handler(index, batch_conds, root, kw):
        if index == 3:
            res = _failed_batch_result(batch_conds, failure_kind='applicability', reason='low-Re > 5%')
            _set_batch_cond_elig(res, 'C1', _make_low_re_elig(
                share_b=0.062, formal=False, exploration=False, unapproved_rejects=_low_re_reject_tokens('B', 0.062),
            ))
            return res
        if index == 4:
            res = _failed_batch_result(batch_conds, failure_kind='not_converged', reason='solve failed')
            _set_batch_cond_elig(res, 'C1', _make_low_re_elig(
                share_a=None, share_b=None, formal=False, exploration=False, unapproved_rejects=['solve_failed'],
            ))
            return res
        res = _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {
                'Q_cold': 70000.0 + 14000.0 * c.geometry.L_dom_m,
                'dP_A': 11000.0 + 4000.0 * c.geometry.L_dom_m / c.geometry.H_dom_m,
                'dP_B': 5500.0 + 1500.0 * c.geometry.H_dom_m,
            },
        )
        _set_batch_cond_elig(res, 'C1', _make_low_re_elig(share_b=0.015 + 0.008 * min(index, 4), formal=False, exploration=True))
        return res

    _patch_fake_compact_batch(monkeypatch, _handler)
    ref_dir = tmp_path / 'bo_ref'
    ref = opt.run_parametric_optimization(
        conds, output_dir=ref_dir, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements=req, method='qlognehvi', n_init=3, n_iter=4, q_batch=1, seed=7, workers=1,
        allow_low_re_corners=True, max_low_re_heat_share=0.05,
    )
    assert [p['failure_margin_channels'] for p in ref['proposals']] == [[], ['low_re_heat_share:C1.B'], ['low_re_heat_share:C1.B'], ['low_re_heat_share:C1.B']]
    assert [p['failure_residual_active'] for p in ref['proposals']] == [False, False, True, True]
    opt.validate_completed_parametric_archive(ref_dir)

    # Pause/resume parity at inactive, margin-only, and margin+residual boundaries.
    for pause_at in (3, 4, 5):
        p_ev = Event()
        p_dir = tmp_path / f'bo_paused_{pause_at}'
        with pytest.raises(PausedRun):
            opt.run_parametric_optimization(
                conds, output_dir=p_dir, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
                parametric_requirements=req, method='qlognehvi', n_init=3, n_iter=4, q_batch=1, seed=7, workers=1,
                allow_low_re_corners=True, max_low_re_heat_share=0.05,
                on_update=lambda s, target=pause_at, ev=p_ev: ev.set() if s['report']['n_evaluated'] == target else None,
                pause_check=p_ev.is_set,
            )
        res = opt.resume_parametric_optimization(p_dir / 'optimization.json', output_dir=tmp_path / f'bo_res_{pause_at}', workers=1)
        assert [p['x_decisions'] for p in res['proposals']] == [p['x_decisions'] for p in ref['proposals']]
        assert [p['selected_log_p_usable'] for p in res['proposals']] == [p['selected_log_p_usable'] for p in ref['proposals']]
        assert res['hypervolume'] == pytest.approx(ref['hypervolume'], rel=0.0, abs=1e-12)

    def _clone_mut(src_dir: Path, tag: str, mut_fn, *, strip_batch_wm: bool = False) -> Path:
        dst = tmp_path / f'tamper_{tag}'
        shutil.copytree(src_dir, dst)
        inp = json.loads((dst / 'optimization-input.json').read_text(encoding='utf-8'))
        rec = json.loads((dst / 'optimization.json').read_text(encoding='utf-8'))
        mut_fn(inp, rec)
        (dst / 'optimization-input.json').write_text(json.dumps(inp, indent=2) + '\n', encoding='utf-8')
        (dst / 'optimization.json').write_text(json.dumps(rec, indent=2) + '\n', encoding='utf-8')
        if strip_batch_wm:
            for bp in sorted(dst.glob('design_*/batch.json')):
                bdoc = json.loads(bp.read_text(encoding='utf-8'))
                for crow in bdoc.get('conditions') or ():
                    if isinstance(crow, dict):
                        crow.pop('water_subcooling_margin', None)
                bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
        return dst

    # 1. Retired gp_usability_v1 and gp_margin_usability_v2 MUST be rejected EVERYWHERE (incl. allow_pre_4d_archive=True).
    for retired in ('gp_usability_v1', 'gp_margin_usability_v2'):
        bad_ret = _clone_mut(
            ref_dir, f'retired_{retired}',
            lambda i, r, m=retired: (i.__setitem__('failure_model', m), r.__setitem__('failure_model', m), r['failure_model_summary'].__setitem__('model', m)),
        )
        with pytest.raises(ValueError, match='gp_failure_handling_v1'):
            opt.validate_completed_parametric_archive(bad_ret)
        with pytest.raises(ValueError, match='gp_failure_handling_v1'):
            opt.validate_completed_parametric_archive(bad_ret, allow_pre_4d_archive=True)
        with pytest.raises(ValueError, match='gp_failure_handling_v1'):
            opt.resume_parametric_optimization(bad_ret / 'optimization.json', output_dir=tmp_path / f'res_{retired}', workers=1)
        with pytest.raises(ValueError, match='gp_failure_handling_v1'):
            opt.repeat_parametric_optimization(bad_ret / 'optimization-input.json', output_dir=tmp_path / f'rep_{retired}', on_output_created=lambda p: None, workers=1)

    # 2. Old Sobol ('none') without layer1_prescreen_policy MUST be rejected on resume/repeat/default validator, accepted only read-only.
    sob_dir = tmp_path / 'sob_src'
    opt.run_parametric_optimization(
        conds, output_dir=sob_dir, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements=req, method='sobol', n_init=2, n_iter=1, seed=7, workers=1,
    )

    def _strip_all_pr4d_fields(i, r):
        """Strip every PR 4d-exclusive field to build a true uniform pre-4d archive fixture."""
        i.pop('layer1_prescreen_policy', None)
        i.pop('failure_model', None)
        i.pop('failure_model_summary', None)
        r.pop('layer1_prescreen_policy', None)
        r.pop('failure_model', None)
        r.pop('failure_model_summary', None)
        r.pop('auto_fine_check_deferrals', None)
        for row in r.get('history') or ():
            if isinstance(row, dict):
                row.pop('water_subcooling_margin', None)
        for p in r.get('proposals') or ():
            if isinstance(p, dict):
                for k in opt._NEW_FAILURE_PROPOSAL_KEYS:
                    p.pop(k, None)
        fcs = r.get('fine_check_summary')
        if isinstance(fcs, dict):
            fcs.pop('auto_fine_checks_attempted', None)
            fcs.pop('auto_deferrals_count', None)
            fcs.pop('auto_deferred_indices', None)
        for entry in (r.get('fine_checks') or {}).values():
            if isinstance(entry, dict):
                entry.pop('water_subcooling_margin', None)
        ps = r.get('analytic_prescreen')
        if isinstance(ps, dict):
            ps.pop('rejection_counts', None)
            if isinstance(ps.get('initial'), dict):
                ps['initial'].pop('rejection_counts', None)
            for it in ps.get('iterations') or ():
                if isinstance(it, dict):
                    it.pop('rejection_counts', None)
                    for rd in it.get('rounds') or ():
                        if isinstance(rd, dict):
                            rd.pop('rejection_counts', None)

    old_sob = _clone_mut(sob_dir, 'old_sobol', _strip_all_pr4d_fields, strip_batch_wm=True)
    assert 'water_subcooling_margin' not in json.loads((old_sob / 'design_0000' / 'batch.json').read_text(encoding='utf-8'))['conditions'][0]
    assert 'auto_fine_checks_attempted' not in json.loads((old_sob / 'optimization.json').read_text(encoding='utf-8')).get('fine_check_summary', {})
    with pytest.raises(ValueError):
        opt.validate_completed_parametric_archive(old_sob)
    with pytest.raises(ValueError):
        opt.resume_parametric_optimization(old_sob / 'optimization.json', output_dir=tmp_path / 'old_sob_res', workers=1)
    with pytest.raises(ValueError):
        opt.repeat_parametric_optimization(old_sob / 'optimization-input.json', output_dir=tmp_path / 'old_sob_rep', on_output_created=lambda p: None, workers=1)
    assert opt.validate_completed_parametric_archive(old_sob, allow_pre_4d_archive=True)['status'] == 'completed'

    # 3. Uniform pre-4d BO archive: rejected by default/resume/repeat, accepted read-only via allow_pre_4d_archive=True;
    #    injecting ANY single PR 4d field creates a mixed archive rejected even with allow_pre_4d_archive=True (M3 / r2 M1).
    pre_dir = _clone_mut(ref_dir, 'pre4d_bo', _strip_all_pr4d_fields, strip_batch_wm=True)
    assert 'water_subcooling_margin' not in json.loads((pre_dir / 'design_0000' / 'batch.json').read_text(encoding='utf-8'))['conditions'][0]
    assert 'auto_fine_checks_attempted' not in json.loads((pre_dir / 'optimization.json').read_text(encoding='utf-8')).get('fine_check_summary', {})
    with pytest.raises(ValueError):
        opt.validate_completed_parametric_archive(pre_dir)
    with pytest.raises(ValueError):
        opt.resume_parametric_optimization(pre_dir / 'optimization.json', output_dir=tmp_path / 'pre_res', workers=1)
    with pytest.raises(ValueError):
        opt.repeat_parametric_optimization(pre_dir / 'optimization-input.json', output_dir=tmp_path / 'pre_rep', on_output_created=lambda p: None, workers=1)
    loaded_pre = opt.validate_completed_parametric_archive(pre_dir, allow_pre_4d_archive=True)
    assert loaded_pre['status'] == 'completed' and 'failure_model' not in loaded_pre

    mixed_cases = [
        ('mixed_prop', lambda i, r: r['proposals'][0].__setitem__('failure_guard_mode', 'inactive')),
        ('mixed_hist_wm', lambda i, r: r['history'][0].__setitem__('water_subcooling_margin', {'C1': {'A': None, 'B': None}})),
        ('mixed_def', lambda i, r: r.__setitem__('auto_fine_check_deferrals', {})),
        ('mixed_fcs_att', lambda i, r: r.setdefault('fine_check_summary', {}).__setitem__('auto_fine_checks_attempted', 0)),
        ('mixed_ps_rc', lambda i, r: r['analytic_prescreen'].__setitem__('rejection_counts', {s: 0 for s in PRESCREEN_REJECTION_STAGES})),
        ('mixed_ps_init_rc', lambda i, r: r['analytic_prescreen']['initial'].__setitem__('rejection_counts', {s: 0 for s in PRESCREEN_REJECTION_STAGES})),
    ]
    for m_name, m_fn in mixed_cases:
        mixed_dir = _clone_mut(pre_dir, m_name, m_fn)
        with pytest.raises(ValueError):
            opt.validate_completed_parametric_archive(mixed_dir, allow_pre_4d_archive=True)

    mixed_batch_dir = _clone_mut(pre_dir, 'mixed_batch_wm', lambda i, r: None)
    b0_p = mixed_batch_dir / 'design_0000' / 'batch.json'
    b0_d = json.loads(b0_p.read_text(encoding='utf-8'))
    b0_d['conditions'][0]['water_subcooling_margin'] = {'A': None, 'B': None}
    b0_p.write_text(json.dumps(b0_d, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='water_subcooling_margin'):
        opt.validate_completed_parametric_archive(mixed_batch_dir, allow_pre_4d_archive=True)

    # 4. Normal 4d archive tampers (M3): negative/bool rejection_counts, sum mismatch, deleted auto_fine_check_deferrals.
    bad_neg_rc = _clone_mut(
        ref_dir, 'bad_neg_rc',
        lambda i, r: r['analytic_prescreen']['rejection_counts'].__setitem__('l1b_rounded', -999),
    )
    with pytest.raises(ValueError, match='rejection_counts'):
        opt.validate_completed_parametric_archive(bad_neg_rc)

    bad_bool_rc = _clone_mut(
        ref_dir, 'bad_bool_rc',
        lambda i, r: r['analytic_prescreen']['rejection_counts'].__setitem__('l1b_rounded', True),
    )
    with pytest.raises(ValueError, match='rejection_counts'):
        opt.validate_completed_parametric_archive(bad_bool_rc)

    bad_sum_rc = _clone_mut(
        ref_dir, 'bad_sum_rc',
        lambda i, r: r['analytic_prescreen']['rejection_counts'].__setitem__(
            'l1a_air_df', int(r['analytic_prescreen']['rejection_counts']['l1a_air_df']) + 1,
        ),
    )
    with pytest.raises(ValueError, match='rejection_counts'):
        opt.validate_completed_parametric_archive(bad_sum_rc)

    bad_round_rc = _clone_mut(
        ref_dir, 'bad_round_rc',
        lambda i, r: r['analytic_prescreen']['iterations'][0]['rounds'][0]['rejection_counts'].__setitem__('speed', 77),
    )
    with pytest.raises(ValueError, match='rejection_counts'):
        opt.validate_completed_parametric_archive(bad_round_rc)

    bad_del_def = _clone_mut(
        ref_dir, 'bad_del_def',
        lambda i, r: r.pop('auto_fine_check_deferrals', None),
    )
    with pytest.raises(ValueError, match='auto_fine_check_deferrals'):
        opt.validate_completed_parametric_archive(bad_del_def)

    # 5. layer1_prescreen_policy tamper rejected on both default validator and allow_pre_4d_archive=True.
    bad_l1 = _clone_mut(ref_dir, 'bad_l1_policy', lambda i, r: i['layer1_prescreen_policy'].__setitem__('screen_rounded', False))
    with pytest.raises(ValueError):
        opt.validate_completed_parametric_archive(bad_l1)
    with pytest.raises(ValueError):
        opt.validate_completed_parametric_archive(bad_l1, allow_pre_4d_archive=True)


# ---------------------------------------------------------------------------
# 8. Pending coordinate tamper + BIDIRECTIONAL cross-thread resume (hi <-> 1)
# ---------------------------------------------------------------------------


def test_pr4d_pending_coordinate_tamper_and_bidirectional_cross_thread_resume(tmp_path, monkeypatch):
    """Reject swapped pending coordinates before copytree, and verify bidirectional hi <-> 1 cross-thread resume."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')
    import torch

    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    req = {'objective_mode': 'pareto_q_dp', 'conditions': limits}
    bounds = ((0.7, 1.3), (0.35, 0.65))

    def _handler(index, batch_conds, root, kw):
        if index == 2:
            res = _failed_batch_result(batch_conds, failure_kind='applicability', reason='low-Re > 5%')
            _set_batch_cond_elig(res, 'C1', _make_low_re_elig(
                share_b=0.062, formal=False, exploration=False, unapproved_rejects=_low_re_reject_tokens('B', 0.062),
            ))
            return res
        res = _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {
                'Q_cold': 72000.0 + 1000.0 * index, 'dP_A': 12000.0 + 500.0 * index, 'dP_B': 8000.0,
            },
        )
        _set_batch_cond_elig(res, 'C1', _make_low_re_elig(share_b=0.015 + 0.01 * index, formal=False, exploration=True))
        return res

    # 1. Coordinate-swap tamper rejected before copytree and eval (q=1 and q=2).
    for q_batch, swap_slot in ((1, 0), (2, 1)):
        batch_calls = _patch_fake_compact_batch(monkeypatch, _handler)
        captured: dict[str, object] = {}
        orig_bp = opt.build_filtered_candidate_pool
        orig_ep = opt._evaluate_pool_failure_log_prob

        def _spy_bp(*a, **k):
            pu, pp, ps = orig_bp(*a, **k)
            captured['pool_phys'] = pp.copy()
            return pu, pp, ps

        def _spy_ep(*a, **k):
            lp, sm, el = orig_ep(*a, **k)
            captured['log_p'] = lp.copy()
            return lp, sm, el

        paused_dir = tmp_path / f'h1_paused_q{q_batch}'

        def _pause_exact(state, qb=q_batch, pdir=paused_dir):
            rep = state['report']
            hist = rep['history']
            if qb == 1 and len(rep['proposals']) == 1 and len(hist) == 3 and rep['stage'] == 'evaluation':
                raise PausedRun(pdir / 'optimization.json')
            if qb == 2 and len(rep['proposals']) == 1 and len(hist) == 4 and hist[3]['status'] == 'completed':
                raise PausedRun(pdir / 'optimization.json')

        with monkeypatch.context() as mp:
            mp.setattr(opt, 'build_filtered_candidate_pool', _spy_bp)
            mp.setattr(opt, '_evaluate_pool_failure_log_prob', _spy_ep)
            with pytest.raises(PausedRun):
                opt.run_parametric_optimization(
                    conds, output_dir=paused_dir, variables=('L_dom_m', 'H_dom_m'), bounds=bounds,
                    parametric_requirements=req, method='qlognehvi', n_init=3, n_iter=1, q_batch=q_batch, seed=7, workers=1,
                    allow_low_re_corners=True, max_low_re_heat_share=0.05, on_update=_pause_exact,
                )

        tampered = tmp_path / f'h1_tampered_q{q_batch}'
        shutil.copytree(paused_dir, tampered)
        t_doc = json.loads((tampered / 'optimization.json').read_text(encoding='utf-8'))
        low_idx = int(np.argmin(captured['log_p']))
        t_doc['proposals'][0]['x_decisions'][swap_slot] = captured['pool_phys'][low_idx].tolist()
        (tampered / 'optimization.json').write_text(json.dumps(t_doc, indent=2) + '\n', encoding='utf-8')
        batch_calls.clear()
        out_bad = tmp_path / f'h1_bad_q{q_batch}'
        with pytest.raises(ValueError, match='recomputed log_p'):
            opt.resume_parametric_optimization(tampered / 'optimization.json', output_dir=out_bad, workers=1)
        assert not out_bad.exists() and len(batch_calls) == 0

    # 2. Bidirectional cross-thread resume (explicit 8 -> 1 AND 1 -> 8), covering BOTH water-subcooling
    #    margin GP and S4b residual GP, asserting 1-thread execution INSIDE fit_gpytorch_mll and
    #    _combined_failure_log_prob and byte-identical full-pool log_p across proposal and resume!
    import botorch.fit as botorch_fit

    cfg_w = _air_water_3d_config()
    conds_w = [('C1', cfg_w, 0.877528, 12.0)]

    def _water_res_handler(index, batch_conds, root, kw):
        if index == 2:
            # Unconverged physical failure -> activates S4b residual GP alongside water margin GP!
            return _failed_batch_result(batch_conds, failure_kind='not_converged', reason='physical collapse')
        wm_val = 22.0 - 5.0 * index  # index 0: 22 K, index 1: 17 K (water channel active with 1 fail!)
        return _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {
                'Q_cold': 72000.0 + 1000.0 * index, 'dP_A': 12000.0 + 500.0 * index, 'dP_B': 8000.0,
            },
            water_margin_fn=lambda cid, c, ma, mb, v=wm_val: {'A': None, 'B': _make_water_margin_entry(v)},
        )

    _patch_fake_compact_batch(monkeypatch, _water_res_handler)
    orig_threads = int(torch.get_num_threads())
    hi_threads = 8
    observed_fit_threads: list[int] = []
    observed_eval_threads: list[int] = []
    captured_pool_bytes: dict[str, bytes] = {}
    current_phase = {'tag': ''}

    orig_fit_mll = botorch_fit.fit_gpytorch_mll
    orig_comb = opt._combined_failure_log_prob
    orig_eval_pool = opt._evaluate_pool_failure_log_prob

    def _spy_fit_mll(mll, *a, **k):
        # Capture thread count INSIDE _fit_margin_gp / _fit_usability_gp (only when inside failure model fit).
        observed_fit_threads.append(int(torch.get_num_threads()))
        return orig_fit_mll(mll, *a, **k)

    def _spy_comb(*a, **k):
        observed_eval_threads.append(int(torch.get_num_threads()))
        return orig_comb(*a, **k)

    def _spy_eval_pool(*a, **k):
        lp, sm, el = orig_eval_pool(*a, **k)
        captured_pool_bytes[current_phase['tag']] = np.ascontiguousarray(lp, dtype=np.float64).tobytes()
        return lp, sm, el

    # Spy specifically around _fit_margin_gp and _fit_usability_gp so objective GP fits keep caller threads!
    orig_fit_margin = opt._fit_margin_gp
    orig_fit_usab = opt._fit_usability_gp
    failure_fit_threads: list[tuple[str, int]] = []

    def _wrap_fit_margin(*a, **k):
        before_len = len(observed_fit_threads)
        res = orig_fit_margin(*a, **k)
        for t in observed_fit_threads[before_len:]:
            failure_fit_threads.append(('margin', t))
        return res

    def _wrap_fit_usab(*a, **k):
        before_len = len(observed_fit_threads)
        res = orig_fit_usab(*a, **k)
        for t in observed_fit_threads[before_len:]:
            failure_fit_threads.append(('residual', t))
        return res

    try:
        with monkeypatch.context() as mp:
            mp.setattr(botorch_fit, 'fit_gpytorch_mll', _spy_fit_mll)
            mp.setattr(opt, '_fit_margin_gp', _wrap_fit_margin)
            mp.setattr(opt, '_fit_usability_gp', _wrap_fit_usab)
            mp.setattr(opt, '_combined_failure_log_prob', _spy_comb)
            mp.setattr(opt, '_evaluate_pool_failure_log_prob', _spy_eval_pool)

            # Direction A: Pause under 8 threads -> resume under 1 thread.
            p_hi = tmp_path / 'xthr_paused_8'
            torch.set_num_threads(hi_threads)
            current_phase['tag'] = 'propose_8'
            with pytest.raises(PausedRun):
                opt.run_parametric_optimization(
                    conds_w, output_dir=p_hi, variables=('L_dom_m', 'H_dom_m'), bounds=bounds,
                    parametric_requirements=req, method='qlognehvi', n_init=3, n_iter=1, q_batch=1, seed=7, workers=1,
                    allow_low_re_corners=True, max_low_re_heat_share=1.0,
                    on_update=lambda s: (_ for _ in ()).throw(PausedRun(p_hi / 'optimization.json'))
                    if len(s['report']['proposals']) == 1 and len(s['report']['history']) == 3 and s['report']['stage'] == 'evaluation'
                    else None,
                )
            assert int(torch.get_num_threads()) == hi_threads
            torch.set_num_threads(1)
            current_phase['tag'] = 'resume_8_to_1'
            res_hi_to_1 = opt.resume_parametric_optimization(p_hi / 'optimization.json', output_dir=tmp_path / 'xthr_8_to_1', workers=1)
            assert int(torch.get_num_threads()) == 1 and res_hi_to_1['status'] == 'completed'
            opt.validate_completed_parametric_archive(tmp_path / 'xthr_8_to_1')

            # Direction B: Pause under 1 thread -> resume under 8 threads!
            p_1 = tmp_path / 'xthr_paused_1'
            torch.set_num_threads(1)
            current_phase['tag'] = 'propose_1'
            with pytest.raises(PausedRun):
                opt.run_parametric_optimization(
                    conds_w, output_dir=p_1, variables=('L_dom_m', 'H_dom_m'), bounds=bounds,
                    parametric_requirements=req, method='qlognehvi', n_init=3, n_iter=1, q_batch=1, seed=7, workers=1,
                    allow_low_re_corners=True, max_low_re_heat_share=1.0,
                    on_update=lambda s: (_ for _ in ()).throw(PausedRun(p_1 / 'optimization.json'))
                    if len(s['report']['proposals']) == 1 and len(s['report']['history']) == 3 and s['report']['stage'] == 'evaluation'
                    else None,
                )
            assert int(torch.get_num_threads()) == 1
            torch.set_num_threads(hi_threads)
            current_phase['tag'] = 'resume_1_to_8'
            res_1_to_hi = opt.resume_parametric_optimization(p_1 / 'optimization.json', output_dir=tmp_path / 'xthr_1_to_8', workers=1)
            assert int(torch.get_num_threads()) == hi_threads and res_1_to_hi['status'] == 'completed'
            opt.validate_completed_parametric_archive(tmp_path / 'xthr_1_to_8')

            # Verify BOTH water margin GP AND S4b residual GP ran strictly on 1 thread inside fit_gpytorch_mll!
            margin_t = [t for kind, t in failure_fit_threads if kind == 'margin']
            res_t = [t for kind, t in failure_fit_threads if kind == 'residual']
            assert len(margin_t) >= 4 and all(t == 1 for t in margin_t)
            assert len(res_t) >= 4 and all(t == 1 for t in res_t)
            assert observed_eval_threads and all(t == 1 for t in observed_eval_threads)
            # Full-pool log_p raw float64 bytes MUST be identical across propose_8, resume_8_to_1, propose_1, resume_1_to_8!
            assert set(captured_pool_bytes.keys()) == {'propose_8', 'resume_8_to_1', 'propose_1', 'resume_1_to_8'}
            assert len(set(captured_pool_bytes.values())) == 1
            assert res_hi_to_1['proposals'][0]['selected_log_p_usable'] == res_1_to_hi['proposals'][0]['selected_log_p_usable']
            assert res_hi_to_1['proposals'][0]['failure_margin_channels'] == ['water_subcooling:C1.B']
            assert res_hi_to_1['proposals'][0]['failure_residual_active'] is True
    finally:
        torch.set_num_threads(orig_threads)


# ---------------------------------------------------------------------------
# 9. H1 regression: failure model isolated from Torch default dtype (float32 vs float64)
# ---------------------------------------------------------------------------


def test_pr4d_h1_failure_model_isolated_from_torch_default_dtype(tmp_path, monkeypatch):
    """H1 regression: clean float32 default and external float64 entry produce bit-identical scores, admit masks, and resume."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')
    import torch

    cfg_w = _air_water_3d_config()
    conds_w = [('C1', cfg_w, 0.877528, 12.0)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    req = {'objective_mode': 'pareto_q_dp', 'conditions': limits}
    bounds = ((0.7, 1.3), (0.35, 0.65))
    space = build_parametric_space(
        conds_w, variables=('L_dom_m', 'H_dom_m'), bounds=bounds,
        port_template='full_open', arrangement='cross',
        allow_low_re_corners=True, max_low_re_heat_share=1.0,
    )

    prefix = [
        {'status': 'completed', 'x_decision': [0.75, 0.38], 'water_subcooling_margin': {'C1': {'A': None, 'B': _make_water_margin_entry(24.0)}}},
        {'status': 'completed', 'x_decision': [0.90, 0.45], 'water_subcooling_margin': {'C1': {'A': None, 'B': _make_water_margin_entry(16.0)}}},
        {'status': 'completed', 'x_decision': [1.05, 0.52], 'water_subcooling_margin': {'C1': {'A': None, 'B': _make_water_margin_entry(11.0)}}},
        {'status': 'failed', 'x_decision': [1.22, 0.61], 'failure_kind': 'not_converged', 'water_subcooling_margin': {'C1': {'A': None, 'B': None}}},
    ]
    rng = np.random.default_rng(17)
    pool_u = torch.as_tensor(rng.random((256, 2)), dtype=torch.float64)

    orig_dtype = torch.get_default_dtype()
    results_by_dtype: dict[str, tuple[bytes, list[bool], float]] = {}
    try:
        for label, entry_dtype in (('f32', torch.float32), ('f64', torch.float64)):
            torch.set_default_dtype(entry_dtype)
            m_models, r_model, decomp = opt._fit_failure_models_from_prefix(
                space, prefix, ('C1',), seed=17,
                allow_low_re_corners=True, max_low_re_heat_share=1.0,
            )
            assert torch.get_default_dtype() == entry_dtype
            assert len(m_models) == 1 and r_model is not None
            # Exact float64 lower bound 0.15 (NOT float32-cast 0.15000000596046448!).
            lb = float(r_model.covar_module.base_kernel.raw_lengthscale_constraint.lower_bound.item())
            assert lb == 0.15
            lp, sm, _ = opt._evaluate_pool_failure_log_prob(
                m_models, r_model, pool_u, max_batch_size=128, p_min=opt.DEFAULT_FAILURE_P_MIN,
            )
            assert torch.get_default_dtype() == entry_dtype
            admit = (lp >= math.log(opt.DEFAULT_FAILURE_P_MIN)).tolist()
            results_by_dtype[label] = (np.ascontiguousarray(lp, dtype=np.float64).tobytes(), admit, lb)

        assert results_by_dtype['f32'][0] == results_by_dtype['f64'][0]
        assert results_by_dtype['f32'][1] == results_by_dtype['f64'][1]

        # End-to-end bidirectional pause/resume across default dtypes: float32 -> float64 AND float64 -> float32.
        def _handler(index, batch_conds, root, kw):
            if index == 2:
                return _failed_batch_result(batch_conds, failure_kind='not_converged', reason='physical collapse')
            return _completed_batch_result(
                batch_conds,
                lambda cid, c, ma, mb: {'Q_cold': 72000.0 + 1000.0 * index, 'dP_A': 12000.0 + 400.0 * index, 'dP_B': 8000.0},
                water_margin_fn=lambda cid, c, ma, mb, i=index: {'A': None, 'B': _make_water_margin_entry(20.0 - 4.0 * i)},
            )

        _patch_fake_compact_batch(monkeypatch, _handler)
        resumed_reports: dict[str, dict] = {}
        for tag, pause_dt, resume_dt in (
            ('f32_to_f64', torch.float32, torch.float64),
            ('f64_to_f32', torch.float64, torch.float32),
        ):
            p_dir = tmp_path / f'h1_paused_{tag}'
            torch.set_default_dtype(pause_dt)
            with pytest.raises(PausedRun):
                opt.run_parametric_optimization(
                    conds_w, output_dir=p_dir, variables=('L_dom_m', 'H_dom_m'), bounds=bounds,
                    parametric_requirements=req, method='qlognehvi', n_init=3, n_iter=1, q_batch=1, seed=7, workers=1,
                    allow_low_re_corners=True, max_low_re_heat_share=1.0,
                    on_update=lambda s, pd=p_dir: (_ for _ in ()).throw(PausedRun(pd / 'optimization.json'))
                    if len(s['report']['proposals']) == 1 and len(s['report']['history']) == 3 and s['report']['stage'] == 'evaluation'
                    else None,
                )
            assert torch.get_default_dtype() == pause_dt
            torch.set_default_dtype(resume_dt)
            res_rep = opt.resume_parametric_optimization(
                p_dir / 'optimization.json', output_dir=tmp_path / f'h1_res_{tag}', workers=1,
            )
            assert torch.get_default_dtype() == resume_dt
            assert res_rep['status'] == 'completed'
            resumed_reports[tag] = res_rep

        assert resumed_reports['f32_to_f64']['proposals'][0]['x_decisions'] == resumed_reports['f64_to_f32']['proposals'][0]['x_decisions']
        assert resumed_reports['f32_to_f64']['proposals'][0]['selected_log_p_usable'] == resumed_reports['f64_to_f32']['proposals'][0]['selected_log_p_usable']
    finally:
        torch.set_default_dtype(orig_dtype)


# ---------------------------------------------------------------------------
# 10. H3 regression (optimizer/archive/resume): failed designs preserve converged sibling conditions
# ---------------------------------------------------------------------------


def test_pr4d_h3_failed_design_converged_sibling_and_strict_margin_validation(tmp_path, monkeypatch):
    """H3 regression: strict validation rejects missing/null water_subcooling_margin and preserves converged sibling margins across resume."""
    cfg_w = _air_water_3d_config()
    conds_2 = [('C1', cfg_w, 0.877528, 12.0), ('C2', cfg_w, 0.92, 13.0)]
    limits_2 = {
        'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0},
        'C2': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0},
    }
    req_2 = {'objective_mode': 'pareto_q_dp', 'conditions': limits_2}
    bounds = ((0.7, 1.3), (0.35, 0.65))

    def _two_cond_handler(index, batch_conds, root, kw):
        if index == 1:
            # Failed design where C1 CONVERGED (completed, 12.5 K) while C2 FAILED (unconverged, None).
            res_ok = _completed_batch_result(
                [batch_conds[0]],
                lambda cid, c, ma, mb: {'Q_cold': 74000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
                water_margin_fn=lambda cid, c, ma, mb: {'A': None, 'B': _make_water_margin_entry(12.5)},
            )
            res_fail = _failed_batch_result([batch_conds[1]], failure_kind='not_converged', reason='C2 did not converge')
            return {
                'status': 'failed',
                'reason': 'One or more conditions failed; no aggregate objectives',
                'conditions': [res_ok['conditions'][0], res_fail['conditions'][0]],
                'summaries': {},
            }
        if index == 2:
            # Failed design where C1 converged but was applicability-rejected (still has 11.0 K margin!), C2 completed (16.5 K).
            res_app = _failed_batch_result([batch_conds[0]], failure_kind='applicability', reason='low-Re > cap')
            res_app['conditions'][0]['stage'] = 'qualification'
            res_app['conditions'][0]['water_subcooling_margin'] = {'A': None, 'B': _make_water_margin_entry(11.0)}
            res_ok2 = _completed_batch_result(
                [batch_conds[1]],
                lambda cid, c, ma, mb: {'Q_cold': 75000.0, 'dP_A': 12500.0, 'dP_B': 8200.0},
                water_margin_fn=lambda cid, c, ma, mb: {'A': None, 'B': _make_water_margin_entry(16.5)},
            )
            return {
                'status': 'failed',
                'reason': 'One or more conditions failed; no aggregate objectives',
                'conditions': [res_app['conditions'][0], res_ok2['conditions'][0]],
                'summaries': {},
            }
        return _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {'Q_cold': 72000.0 + 1000.0 * index, 'dP_A': 12000.0, 'dP_B': 8000.0},
            water_margin_fn=lambda cid, c, ma, mb, i=index: {
                'A': None, 'B': _make_water_margin_entry((20.0 if cid == 'C1' else 19.0) + i),
            },
        )

    _patch_fake_compact_batch(monkeypatch, _two_cond_handler)
    paused_dir = tmp_path / 'h3_2cond_paused'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds_2, output_dir=paused_dir, variables=('L_dom_m', 'H_dom_m'), bounds=bounds,
            parametric_requirements=req_2, method='sobol', n_init=3, n_iter=1, q_batch=1, seed=7, workers=1,
            on_update=lambda s: (_ for _ in ()).throw(PausedRun(paused_dir / 'optimization.json'))
            if len(s['report']['history']) == 3 and s['report']['history'][2]['status'] == 'failed'
            else None,
        )

    # Verify failed designs 1 and 2 preserved their converged sibling & applicability-rejected margins!
    p_doc = json.loads((paused_dir / 'optimization.json').read_text(encoding='utf-8'))
    assert p_doc['history'][1]['status'] == 'failed'
    assert p_doc['history'][1]['water_subcooling_margin']['C1']['B']['margin_min_lo_K'] == 12.5
    assert p_doc['history'][1]['water_subcooling_margin']['C2'] == {'A': None, 'B': None}
    assert p_doc['history'][2]['status'] == 'failed'
    assert p_doc['history'][2]['water_subcooling_margin']['C1']['B']['margin_min_lo_K'] == 11.0
    assert p_doc['history'][2]['water_subcooling_margin']['C2']['B']['margin_min_lo_K'] == 16.5

    # Deleting or nulling water_subcooling_margin on a failed row MUST block resume before copytree!
    for mut_name, mut_fn in (
        ('del_fail_wm', lambda d: d['history'][1].pop('water_subcooling_margin', None)),
        ('null_fail_wm', lambda d: d['history'][1].__setitem__('water_subcooling_margin', None)),
        ('del_ok_wm', lambda d: d['history'][0].pop('water_subcooling_margin', None)),
    ):
        bad_p = tmp_path / f'h3_{mut_name}'
        shutil.copytree(paused_dir, bad_p)
        bd = json.loads((bad_p / 'optimization.json').read_text(encoding='utf-8'))
        mut_fn(bd)
        (bad_p / 'optimization.json').write_text(json.dumps(bd, indent=2) + '\n', encoding='utf-8')
        out_bad = tmp_path / f'h3_out_{mut_name}'
        with pytest.raises(ValueError, match='water_subcooling_margin'):
            opt.resume_parametric_optimization(bad_p / 'optimization.json', output_dir=out_bad, workers=1)
        assert not out_bad.exists()

    # Clean resume preserves converged sibling & applicability-rejected margins AND passes archive validation!
    resumed_dir = tmp_path / 'h3_2cond_resumed'
    res_rep = opt.resume_parametric_optimization(paused_dir / 'optimization.json', output_dir=resumed_dir, workers=1)
    assert res_rep['status'] == 'completed'
    assert res_rep['history'][1]['water_subcooling_margin']['C1']['B']['margin_min_lo_K'] == 12.5
    assert res_rep['history'][2]['water_subcooling_margin']['C1']['B']['margin_min_lo_K'] == 11.0
    assert res_rep['history'][2]['water_subcooling_margin']['C2']['B']['margin_min_lo_K'] == 16.5
    opt.validate_completed_parametric_archive(resumed_dir)

    # Confirm extracted Layer 2 channels include the converged sibling & applicability-rejected observations!
    decomp = opt._extract_failure_channels_from_prefix(
        res_rep['history'], ('C1', 'C2'), allow_low_re_corners=True, max_low_re_heat_share=1.0,
    )
    assert ('water_subcooling', 'C1', 'B') in decomp['active_channel_keys']
    assert ('water_subcooling', 'C2', 'B') in decomp['active_channel_keys']
    assert len(decomp['margin_datasets'][('water_subcooling', 'C1', 'B')][1]) == 4  # rows 0, 1, 2, 3!
    assert len(decomp['margin_datasets'][('water_subcooling', 'C2', 'B')][1]) == 3  # rows 0, 2, 3 (row 1 C2 is None)!

    # Deleting last row's water_subcooling_margin on completed archive MUST be rejected by validate_completed_parametric_archive!
    bad_comp = tmp_path / 'h3_bad_comp'
    shutil.copytree(resumed_dir, bad_comp)
    cd = json.loads((bad_comp / 'optimization.json').read_text(encoding='utf-8'))
    cd['history'][-1].pop('water_subcooling_margin')
    (bad_comp / 'optimization.json').write_text(json.dumps(cd, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='water_subcooling_margin'):
        opt.validate_completed_parametric_archive(bad_comp)


# ---------------------------------------------------------------------------
# 11. M2 regression: repeat and standalone fine checks reject effective extrap policy drift
# ---------------------------------------------------------------------------


def test_pr4d_m2_repeat_and_standalone_fine_check_reject_extrap_drift(tmp_path, monkeypatch):
    """M2 regression: both drift directions (False->True and True->False) fail before any write or solve; read-only audit keeps archived value."""
    from tests.python.optimization_tm1.test_pr4d_d2d_fine_check import _build_completed_water_study

    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    req = {'objective_mode': 'pareto_q_dp', 'conditions': limits}
    bounds = ((0.7, 1.3), (0.35, 0.65))

    def _ok_handler(index, batch_conds, root, kw):
        return _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {'Q_cold': 72000.0 + 1000.0 * index, 'dP_A': 12000.0, 'dP_B': 8000.0},
        )

    for direction, init_env, drifted_env, expected_frozen in (
        ('false_to_true', '', 'yes', False),
        ('true_to_false', 'yes', '', True),
    ):
        monkeypatch.setenv('TPMSHX_ALLOW_EXTRAP', init_env)
        calls = _patch_fake_compact_batch(monkeypatch, _ok_handler)
        src_dir = tmp_path / f'm2_src_{direction}'
        opt.run_parametric_optimization(
            conds, output_dir=src_dir, variables=('L_dom_m', 'H_dom_m'), bounds=bounds,
            parametric_requirements=req, method='sobol', n_init=2, n_iter=0, seed=7, workers=1,
        )
        frozen_doc = json.loads((src_dir / 'optimization-input.json').read_text(encoding='utf-8'))
        assert frozen_doc['layer1_prescreen_policy']['effective_preparation_extrap_allow'] is expected_frozen

        # Build a matching full-disk study for standalone fine checks under init_env.
        fc_dir, fc_rec = _build_completed_water_study(
            tmp_path / f'm2_fc_{direction}',
            designs=[{'x': [0.85, 0.45, 0.45], 'Q_cold': 72000.0, 'dP_A': 12000.0, 'dP_B': 6000.0, 'margin_K': 18.0}],
        )
        fc_before_bytes = (fc_dir / 'optimization.json').read_bytes()

        # Flip TPMSHX_ALLOW_EXTRAP to the opposite setting!
        monkeypatch.setenv('TPMSHX_ALLOW_EXTRAP', drifted_env)
        calls.clear()
        fc_solve_calls: list[int] = []
        monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', lambda *a, **k: fc_solve_calls.append(1))

        # 1. repeat_parametric_optimization rejects drift with zero writes and zero solves.
        rep_out = tmp_path / f'm2_rep_{direction}'
        created_flag: list[Path] = []
        with pytest.raises(ValueError, match='effective_preparation_extrap_allow drifted'):
            opt.repeat_parametric_optimization(
                src_dir / 'optimization-input.json',
                output_dir=rep_out,
                on_output_created=lambda p: created_flag.append(p),
                workers=1,
            )
        assert not rep_out.exists() and not created_flag and len(calls) == 0

        # 2. Standalone verify_parametric_design (in-place & with output_dir) rejects drift with zero writes and zero solves.
        v_out = tmp_path / f'm2_verify_out_{direction}'
        with pytest.raises(ValueError, match='effective_preparation_extrap_allow drifted'):
            pfc.verify_parametric_design(fc_dir, 0, output_dir=v_out, workers=1)
        assert not v_out.exists() and len(fc_solve_calls) == 0
        with pytest.raises(ValueError, match='effective_preparation_extrap_allow drifted'):
            pfc.verify_parametric_design(fc_dir, 0, workers=1)
        assert (fc_dir / 'optimization.json').read_bytes() == fc_before_bytes and len(fc_solve_calls) == 0

        # 3. Standalone run_automatic_fine_checks (in-place & with output_dir) rejects drift with zero writes and zero solves.
        a_out = tmp_path / f'm2_auto_out_{direction}'
        with pytest.raises(ValueError, match='effective_preparation_extrap_allow drifted'):
            pfc.run_automatic_fine_checks(fc_dir, output_dir=a_out, workers=1)
        assert not a_out.exists() and len(fc_solve_calls) == 0
        with pytest.raises(ValueError, match='effective_preparation_extrap_allow drifted'):
            pfc.run_automatic_fine_checks(fc_dir, workers=1)
        assert (fc_dir / 'optimization.json').read_bytes() == fc_before_bytes and len(fc_solve_calls) == 0

        # 4. Read-only validation & full disk audit STILL succeed using the archived frozen policy!
        assert opt.validate_completed_parametric_archive(src_dir)['status'] == 'completed'
        assert pfc.audit_fine_check_evidence(fc_dir, fc_rec, strict=True)['valid'] is True


# ---------------------------------------------------------------------------
# 12. r2 H1 regression: real diagnostic_unavailable end-to-end through coarse,
#     failed converged sibling, pause/resume, Layer 2, and strict audit
# ---------------------------------------------------------------------------


def test_pr4d_r2_h1_real_diagnostic_unavailable_end_to_end(tmp_path, monkeypatch):
    """r2 H1 regression: real Stage-1 diagnostic_unavailable passes coarse, failed sibling, pause/resume, and strict audit."""
    from functools import partial
    from types import SimpleNamespace
    from tm1.applications.optimization import multi_condition as mc

    # Produce the exact multi_condition.py diagnostic_unavailable structure using Stage-1 scan exhaustion.
    field_diag = SimpleNamespace(
        run_status={'execution': 'completed', 'converged': True},
        metadata={'parameters': {'fluid_type_A': 'air', 'fluid_type_B': 'water'}},
        fields={
            'Tb': np.array([300.0, 310.0], dtype=np.float64),
            'P_report_B': np.array([101325.0, 101325.0], dtype=np.float64),
        },
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            mc,
            'exact_field_subcooling_margin_K',
            partial(mc.exact_field_subcooling_margin_K, t_max_scan=350.0),
        )
        real_diag_wm = mc.extract_water_subcooling_margins(field_diag)
    assert real_diag_wm['A'] is None
    assert real_diag_wm['B']['status'] == 'diagnostic_unavailable'
    assert real_diag_wm['B']['margin_min_lo_K'] is None
    assert real_diag_wm['B']['diagnostic_error']

    cfg_w = _air_water_3d_config()
    req_1 = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}},
    }
    bounds = ((0.7, 1.3), (0.35, 0.65))

    # A. Successful Sobol coarse run carrying real diagnostic_unavailable (exact Astra diagnostic_stage1.py case).
    def _ok_diag_handler(index, batch_conds, root, kw):
        return _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {'Q_cold': 72000.0 + 500.0 * index, 'dP_A': 12000.0, 'dP_B': 8000.0},
            water_margin_fn=lambda *a: deepcopy(real_diag_wm),
        )

    ok_dir = tmp_path / 'h1_ok_diag'
    with monkeypatch.context() as mp:
        _patch_fake_compact_batch(mp, _ok_diag_handler)
        rep_ok = opt.run_parametric_optimization(
            [('C1', cfg_w, 0.877528, 12.0)],
            output_dir=ok_dir,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=bounds,
            parametric_requirements=req_1,
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=7,
            workers=1,
        )
    assert rep_ok['status'] == 'completed'
    assert rep_ok['stop_reason'] != 'fatal_error'
    assert all(r['status'] == 'completed' for r in rep_ok['history'])
    assert rep_ok['history'][0]['water_subcooling_margin']['C1']['B']['status'] == 'diagnostic_unavailable'
    assert opt.validate_completed_parametric_archive(ok_dir)['status'] == 'completed'
    # Diagnostic must NOT create a fake failure or GP observation.
    decomp_ok = opt._extract_failure_channels_from_prefix(
        rep_ok['history'], ('C1',), allow_low_re_corners=True, max_low_re_heat_share=1.0,
    )
    assert decomp_ok['trigger_active'] is False
    assert decomp_ok['water_trigger_active'] is False
    assert decomp_ok['margin_datasets'] == {}

    # B. Failed 2-condition design with converged sibling C1 carrying real diagnostic_unavailable across pause/resume.
    conds_2 = [('C1', cfg_w, 0.877528, 12.0), ('C2', cfg_w, 0.92, 13.0)]
    req_2 = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {
            'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0},
            'C2': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0},
        },
    }

    def _sibling_diag_handler(index, batch_conds, root, kw):
        if index == 1:
            res_ok = _completed_batch_result(
                [batch_conds[0]],
                lambda cid, c, ma, mb: {'Q_cold': 74000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
                water_margin_fn=lambda *a: deepcopy(real_diag_wm),
            )
            res_fail = _failed_batch_result([batch_conds[1]], failure_kind='not_converged', reason='C2 failed')
            return {
                'status': 'failed',
                'reason': 'One or more conditions failed; no aggregate objectives',
                'conditions': [res_ok['conditions'][0], res_fail['conditions'][0]],
                'summaries': {},
            }
        return _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {'Q_cold': 72000.0 + 1000.0 * index, 'dP_A': 12000.0, 'dP_B': 8000.0},
            water_margin_fn=lambda cid, c, ma, mb, i=index: {
                'A': None, 'B': _make_water_margin_entry((20.0 if cid == 'C1' else 19.0) + i),
            },
        )

    sib_paused = tmp_path / 'h1_sib_paused'
    sib_resumed = tmp_path / 'h1_sib_resumed'
    with monkeypatch.context() as mp:
        _patch_fake_compact_batch(mp, _sibling_diag_handler)
        with pytest.raises(PausedRun):
            opt.run_parametric_optimization(
                conds_2,
                output_dir=sib_paused,
                variables=('L_dom_m', 'H_dom_m'),
                bounds=bounds,
                parametric_requirements=req_2,
                method='sobol',
                n_init=2,
                n_iter=1,
                q_batch=1,
                seed=7,
                workers=1,
                on_update=lambda s: (_ for _ in ()).throw(PausedRun(sib_paused / 'optimization.json'))
                if len(s['report']['history']) == 2 and s['report']['history'][1]['status'] == 'failed'
                else None,
            )
        rep_sib = opt.resume_parametric_optimization(sib_paused / 'optimization.json', output_dir=sib_resumed, workers=1)
    assert rep_sib['status'] == 'completed'
    assert rep_sib['history'][1]['status'] == 'failed'
    assert rep_sib['history'][1]['water_subcooling_margin']['C1']['B']['status'] == 'diagnostic_unavailable'
    assert rep_sib['history'][1]['water_subcooling_margin']['C1']['B']['margin_min_lo_K'] is None
    assert rep_sib['history'][1]['water_subcooling_margin']['C2'] == {'A': None, 'B': None}
    assert opt.validate_completed_parametric_archive(sib_resumed)['status'] == 'completed'
    # Only finite completed rows (0 and 2) enter C1.B GP water observations; diagnostic_unavailable row 1 does NOT!
    decomp_sib = opt._extract_failure_channels_from_prefix(
        rep_sib['history'], ('C1', 'C2'), allow_low_re_corners=True, max_low_re_heat_share=1.0,
    )
    assert len(decomp_sib['margin_datasets'][('water_subcooling', 'C1', 'B')][1]) == 2
    assert len(decomp_sib['margin_datasets'][('water_subcooling', 'C2', 'B')][1]) == 2

    # C. Full on-disk strict audit accepts real diagnostic_unavailable, and rejects unknown or contradictory statuses!
    from tests.python.optimization_tm1.test_parametric_fine_check import _write_fake_batch
    audit_dir = tmp_path / 'h1_audit_diag'
    audit_policy = {
        'allow_nu_re_extrapolation': False,
        'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0,
        'allow_df_speed_admission': False,
        'allow_calibration_transfer': False,
    }

    def _auditable_diag_eval(batch_conds, *, output_dir, **kwargs):
        dest = Path(output_dir)
        idx = int(dest.name.split('_')[-1])
        wm_b = deepcopy(real_diag_wm['B']) if idx == 0 else _make_water_margin_entry(18.0, stage=None)
        return _write_fake_batch(
            dest,
            batch_conds,
            metrics_fn=lambda *a, i=idx: {
                'Q_hot': 72000.0 + 6000.0 * i, 'Q_cold': 72000.0 + 6000.0 * i, 'dP_A': 12000.0 + 4000.0 * i, 'dP_B': 6000.0,
            },
            formal=True,
            exploration=False,
            low_re_share=None,
            policy=audit_policy,
            water_margins={'C1': {'A': None, 'B': wm_b}},
        )

    with monkeypatch.context() as mp:
        mp.setattr(opt, 'evaluate_compact_condition_batch', _auditable_diag_eval)
        audit_rec = opt.run_parametric_optimization(
            [('C1', cfg_w, 0.877528, 12.0)],
            output_dir=audit_dir,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=bounds,
            parametric_requirements=req_1,
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=7,
            workers=1,
            allow_low_re_corners=True,
            max_low_re_heat_share=1.0,
        )
    assert opt.validate_completed_parametric_archive(audit_dir)['status'] == 'completed'
    assert pfc.audit_fine_check_evidence(audit_dir, audit_rec, strict=True)['valid'] is True

    for bad_tag, bad_b in (
        ('non_boiling_diagnostic', {'status': 'non_boiling_diagnostic', 'margin_min_lo_K': None}),
        ('diag_finite_lo', {'status': 'diagnostic_unavailable', 'margin_min_lo_K': 10.0, 'diagnostic_error': 'bad'}),
        ('diag_empty_err', {'status': 'diagnostic_unavailable', 'margin_min_lo_K': None, 'diagnostic_error': ''}),
    ):
        bad_dir = tmp_path / f'h1_bad_{bad_tag}'
        shutil.copytree(audit_dir, bad_dir)
        b0p = bad_dir / 'design_0000' / 'batch.json'
        b0d = json.loads(b0p.read_text(encoding='utf-8'))
        b0d['conditions'][0]['water_subcooling_margin'] = {'A': None, 'B': bad_b}
        b0p.write_text(json.dumps(b0d, indent=2) + '\n', encoding='utf-8')
        o0p = bad_dir / 'optimization.json'
        o0d = json.loads(o0p.read_text(encoding='utf-8'))
        bad_b_st = dict(bad_b, stage='raw_coarse')
        o0d['history'][0]['water_subcooling_margin'] = {'C1': {'A': None, 'B': bad_b_st}}
        o0p.write_text(json.dumps(o0d, indent=2) + '\n', encoding='utf-8')
        with pytest.raises(ValueError):
            opt.validate_completed_parametric_archive(bad_dir)
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.audit_fine_check_evidence(bad_dir, o0d, strict=True)


# ---------------------------------------------------------------------------
# 13. r2 M1 regression: true pre-4d single-field mixed rejections + BO rounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'field_case',
    [
        'fcs_auto_attempted',
        'batch_water_margin',
        'history_water_margin',
        'auto_deferrals',
        'prescreen_rc',
        'prescreen_init_rc',
    ],
)
def test_pr4d_r2_m1_pre4d_mixed_single_field_rejections(tmp_path, monkeypatch, field_case):
    """r2 M1 regression: each single PR 4d field mixed into a true pre-4d archive is independently rejected."""
    from tests.python.optimization_tm1.test_parametric_fine_check import _write_fake_batch

    cfg_w = _air_water_3d_config()
    req_1 = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}},
    }
    policy = {
        'allow_nu_re_extrapolation': False,
        'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0,
        'allow_df_speed_admission': False,
        'allow_calibration_transfer': False,
    }
    src_dir = tmp_path / f'm1_src_{field_case}'

    def _auditable_eval(batch_conds, *, output_dir, **kwargs):
        dest = Path(output_dir)
        idx = int(dest.name.split('_')[-1])
        return _write_fake_batch(
            dest,
            batch_conds,
            metrics_fn=lambda *a, i=idx: {
                'Q_hot': 72000.0 + 6000.0 * i, 'Q_cold': 72000.0 + 6000.0 * i, 'dP_A': 12000.0 + 4000.0 * i, 'dP_B': 6000.0,
            },
            formal=True,
            exploration=False,
            low_re_share=None,
            policy=policy,
            water_margins={'C1': {'A': None, 'B': _make_water_margin_entry(18.0 + idx, stage=None)}},
        )

    with monkeypatch.context() as mp:
        mp.setattr(opt, 'evaluate_compact_condition_batch', _auditable_eval)
        opt.run_parametric_optimization(
            [('C1', cfg_w, 0.877528, 12.0)],
            output_dir=src_dir,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements=req_1,
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=7,
            workers=1,
            allow_low_re_corners=True,
            max_low_re_heat_share=1.0,
        )

    # Convert to a true uniform pre-4d archive (including stripping auto_fine_checks_attempted and batch water margins).
    inp_p = src_dir / 'optimization-input.json'
    rec_p = src_dir / 'optimization.json'
    inp = json.loads(inp_p.read_text(encoding='utf-8'))
    rec = json.loads(rec_p.read_text(encoding='utf-8'))
    for doc in (inp, rec):
        doc.pop('layer1_prescreen_policy', None)
        doc.pop('failure_model', None)
        doc.pop('failure_model_summary', None)
    rec.pop('auto_fine_check_deferrals', None)
    for row in rec['history']:
        row.pop('water_subcooling_margin', None)
    fcs = rec.get('fine_check_summary')
    if isinstance(fcs, dict):
        fcs.pop('auto_fine_checks_attempted', None)
        fcs.pop('auto_deferrals_count', None)
        fcs.pop('auto_deferred_indices', None)
    ps = rec.get('analytic_prescreen')
    if isinstance(ps, dict):
        ps.pop('rejection_counts', None)
        if isinstance(ps.get('initial'), dict):
            ps['initial'].pop('rejection_counts', None)
        for it in ps.get('iterations') or ():
            it.pop('rejection_counts', None)
    inp_p.write_text(json.dumps(inp, indent=2) + '\n', encoding='utf-8')
    rec_p.write_text(json.dumps(rec, indent=2) + '\n', encoding='utf-8')
    for bp in sorted(src_dir.glob('design_*/batch.json')):
        bdoc = json.loads(bp.read_text(encoding='utf-8'))
        for crow in bdoc.get('conditions') or ():
            crow.pop('water_subcooling_margin', None)
        bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')

    # Clean true pre-4d fixture passes read-only validation AND strict audit with allow_pre_4d_archive=True.
    assert opt.validate_completed_parametric_archive(src_dir, allow_pre_4d_archive=True)['status'] == 'completed'
    assert pfc.audit_fine_check_evidence(src_dir, rec, strict=True, allow_pre_4d_archive=True)['valid'] is True

    # Inject exactly ONE PR 4d field and assert rejection.
    mut_rec = deepcopy(rec)
    check_audit = True
    if field_case == 'fcs_auto_attempted':
        mut_rec.setdefault('fine_check_summary', {})['auto_fine_checks_attempted'] = 0
    elif field_case == 'batch_water_margin':
        b0p = src_dir / 'design_0000' / 'batch.json'
        b0d = json.loads(b0p.read_text(encoding='utf-8'))
        b0d['conditions'][0]['water_subcooling_margin'] = {'A': None, 'B': None}
        b0p.write_text(json.dumps(b0d, indent=2) + '\n', encoding='utf-8')
    elif field_case == 'history_water_margin':
        mut_rec['history'][0]['water_subcooling_margin'] = {'C1': {'A': None, 'B': None}}
    elif field_case == 'auto_deferrals':
        mut_rec['auto_fine_check_deferrals'] = {}
    elif field_case == 'prescreen_rc':
        mut_rec['analytic_prescreen']['rejection_counts'] = {s: 0 for s in PRESCREEN_REJECTION_STAGES}
        check_audit = False
    elif field_case == 'prescreen_init_rc':
        mut_rec['analytic_prescreen']['initial']['rejection_counts'] = {s: 0 for s in PRESCREEN_REJECTION_STAGES}
        check_audit = False
    rec_p.write_text(json.dumps(mut_rec, indent=2) + '\n', encoding='utf-8')

    with pytest.raises(ValueError):
        opt.validate_completed_parametric_archive(src_dir, allow_pre_4d_archive=True)
    if check_audit:
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.audit_fine_check_evidence(src_dir, mut_rec, strict=True, allow_pre_4d_archive=True)


def test_pr4d_r2_m1_sobol_valid_without_rounds(tmp_path, monkeypatch):
    """r2 M1 regression: PR 4d Sobol archive with iterations has no per-round list and stays valid."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    req = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}},
    }
    _patch_fake_compact_batch(
        monkeypatch,
        lambda i, c, r, kw: _completed_batch_result(
            c, lambda *a: {'Q_cold': 72000.0 + 500.0 * i, 'dP_A': 12000.0, 'dP_B': 8000.0},
        ),
    )
    sob_dir = tmp_path / 'm1_sobol_ok'
    rep = opt.run_parametric_optimization(
        conds, output_dir=sob_dir, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements=req, method='sobol', n_init=2, n_iter=1, q_batch=1, seed=7, workers=1,
    )
    assert len(rep['analytic_prescreen']['iterations']) == 1
    assert 'rounds' not in rep['analytic_prescreen']['iterations'][0]
    assert 'replaced_feasible' not in rep['analytic_prescreen']['iterations'][0]
    assert opt.validate_completed_parametric_archive(sob_dir)['status'] == 'completed'


@pytest.mark.parametrize(
    'round_case',
    [
        'delete_rounds',
        'empty_rounds',
        'rounds_used_mismatch',
        'bad_round_number',
        'negative_generated',
        'bad_partition_sum',
        'surviving_mismatch',
        'dedupe_sum_mismatch',
        'stage_mismatch',
        'delete_excluded_dedupe',
        'delete_excluded_failure_radius',
        'delete_replaced_feasible',
        'replaced_feasible_mismatch',
    ],
)
def test_pr4d_r2_m1_bo_prescreen_rounds_single_field_rejections(tmp_path, monkeypatch, round_case):
    """r2 M1 / r3 Low 2 regression: each BO analytic_prescreen per-round and summary anomaly is independently rejected."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')

    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    req = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}},
    }
    _patch_fake_compact_batch(
        monkeypatch,
        lambda i, c, r, kw: _completed_batch_result(
            c, lambda *a: {'Q_cold': 72000.0 + 1000.0 * i, 'dP_A': 12000.0 + 200.0 * i, 'dP_B': 8000.0},
        ),
    )
    bo_dir = tmp_path / f'm1_bo_{round_case}'
    opt.run_parametric_optimization(
        conds, output_dir=bo_dir, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements=req, method='qlognehvi', n_init=2, n_iter=1, q_batch=1, seed=7, workers=1,
    )
    assert opt.validate_completed_parametric_archive(bo_dir)['status'] == 'completed'

    rec_p = bo_dir / 'optimization.json'
    doc = json.loads(rec_p.read_text(encoding='utf-8'))
    it0 = doc['analytic_prescreen']['iterations'][0]
    if round_case == 'delete_rounds':
        it0.pop('rounds')
    elif round_case == 'empty_rounds':
        it0['rounds'] = []
    elif round_case == 'rounds_used_mismatch':
        it0['rounds_used'] = int(it0['rounds_used']) + 1
    elif round_case == 'bad_round_number':
        it0['rounds'][0]['round'] = 2
    elif round_case == 'negative_generated':
        it0['rounds'][0]['generated'] = -1
    elif round_case == 'bad_partition_sum':
        it0['rounds'][0]['generated'] = int(it0['rounds'][0]['generated']) + 1
    elif round_case == 'surviving_mismatch':
        # Keep per-round conservation intact while violating final surviving == pool_feasible.
        it0['rounds'][-1]['surviving'] = int(it0['rounds'][-1]['surviving']) - 1
        it0['rounds'][-1]['excluded_dedupe'] = int(it0['rounds'][-1]['excluded_dedupe']) + 1
        it0['excluded_dedupe'] = int(it0['excluded_dedupe']) + 1
    elif round_case == 'dedupe_sum_mismatch':
        it0['excluded_dedupe'] = int(it0['excluded_dedupe']) + 1
    elif round_case == 'stage_mismatch':
        it0['rounds'][0]['rejection_counts']['speed'] = 77
    elif round_case == 'delete_excluded_dedupe':
        it0.pop('excluded_dedupe')
    elif round_case == 'delete_excluded_failure_radius':
        it0.pop('excluded_failure_radius')
    elif round_case == 'delete_replaced_feasible':
        it0.pop('replaced_feasible')
    elif round_case == 'replaced_feasible_mismatch':
        it0['replaced_feasible'] = int(it0['replaced_feasible']) + 1
    rec_p.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')

    with pytest.raises(ValueError):
        opt.validate_completed_parametric_archive(bo_dir)


@pytest.mark.parametrize('method_name', ['sobol', 'qlognehvi'])
def test_hardening_pr4d_r4_h1_paused_design_missing_water_margin_rejected_before_copy_and_publish(
    tmp_path, monkeypatch, method_name,
):
    """PR 4d r4 H1: Paused design with failed condition missing water_subcooling_margin is rejected before copy or first publish."""
    import shutil
    from types import SimpleNamespace
    from tm1.applications.optimization import multi_condition as mc
    from tm1.run_control.module_ports import RunControl

    if method_name == 'qlognehvi':
        pytest.importorskip('botorch')

    stub_lib = tmp_path / 'stub_solver.pyd'
    stub_lib.write_bytes(b'stub')
    stub_ctrl = RunControl(native_library=str(stub_lib))

    cfg = _air_water_3d_config()
    conds = [('C1', cfg, 0.877528, 12.0)]
    req = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}},
    }

    def _handler(i, cs, root, kw):
        if i == 2:
            res = _failed_batch_result(cs, failure_kind='applicability', reason='optimization qualification failed')
            res['conditions'][0].update(
                water_subcooling_margin={'A': None, 'B': _make_water_margin_entry(7.0, stage=None)},
                directory='condition_001',
                case_id='example:C1',
            )
            return res
        return _completed_batch_result(
            cs,
            lambda cid, c, ma, mb: {'Q_cold': 70000.0 + 3000.0 * i, 'dP_A': 12000.0 + 2000.0 * i, 'dP_B': 6000.0},
            water_margin_fn=lambda cid, c, ma, mb: {'A': None, 'B': _make_water_margin_entry(17.0, stage=None)},
        )

    calls: list[str] = []

    def _field_result(*args, **kwargs):
        calls.append(str(args[2]))
        field = SimpleNamespace(
            run_status={'execution': 'completed', 'converged': True},
            metadata={'parameters': {'fluid_type_A': 'air', 'fluid_type_B': 'water'}},
            fields={'Tb': np.array([310.0, 366.12]), 'P_report_B': np.array([101325.0, 101325.0])},
        )
        perf = SimpleNamespace(
            qualification={
                'definition': 'result_qualification_v1',
                'source_result_id': 'res-h1-stub',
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
        )
        return field, perf

    def _reject_metrics(*args, **kwargs):
        acceptances = kwargs.get('acceptances')
        if acceptances is not None:
            acceptances['C1'] = {
                'passed': False,
                'strict_passed': False,
                'nu_re_extrapolated': False,
                'extrapolation_checks': [],
                'low_re_corners': None,
                'calibration_transfer': None,
            }
        raise ValueError('candidate condition C1: optimization qualification failed: applicability')

    def _block_solve(*args, **kwargs):
        raise AssertionError('Unexpected solver call during resume')

    real_batch = mc.evaluate_compact_condition_batch
    monkeypatch.setattr(mc, '_solve_condition', _field_result)
    monkeypatch.setattr(mc, '_condition_metrics', _reject_metrics)
    monkeypatch.setattr(mc, 'retain_runtime', lambda lib, path: lib)
    _patch_fake_compact_batch(monkeypatch, _handler)
    fake_batch = opt.evaluate_compact_condition_batch

    def _batch_wrapper(cs, *, output_dir, **kw):
        if Path(output_dir).name == 'design_0002':
            return real_batch(cs, output_dir=output_dir, **kw)
        return fake_batch(cs, output_dir=output_dir, **kw)

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _batch_wrapper)

    ck = tmp_path / f'h1_ck_{method_name}'
    with pytest.raises(opt.PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=ck,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements=req,
            method=method_name,
            n_init=3,
            n_iter=1 if method_name != 'sobol' else 0,
            seed=7,
            control=stub_ctrl,
            workers=1,
            pause_check=lambda: bool(calls),
        )
    assert len(calls) == 1
    ck_opt = json.loads((ck / 'optimization.json').read_text(encoding='utf-8'))
    ck_b2 = json.loads((ck / 'design_0002' / 'batch.json').read_text(encoding='utf-8'))
    assert ck_opt['history'][-1]['status'] == 'paused'
    assert ck_b2['status'] == 'paused'
    assert ck_b2['conditions'][0]['status'] == 'failed'
    assert ck_b2['conditions'][0]['water_subcooling_margin']['B']['margin_min_lo_K'] == pytest.approx(7.0, abs=0.05)

    monkeypatch.setattr(mc, '_solve_condition', _block_solve)

    # 1. Tampered variants (removed key, null map, contradictory available+diagnostic_error) MUST fail BEFORE copy.
    for bad_tag in ('removed', 'null', 'contradictory'):
        src = tmp_path / f'h1_src_{method_name}_{bad_tag}'
        dst = tmp_path / f'h1_dst_{method_name}_{bad_tag}'
        shutil.copytree(ck, src)
        bp = src / 'design_0002' / 'batch.json'
        bdoc = json.loads(bp.read_text(encoding='utf-8'))
        row0 = bdoc['conditions'][0]
        if bad_tag == 'removed':
            row0.pop('water_subcooling_margin')
        elif bad_tag == 'null':
            row0['water_subcooling_margin'] = None
        elif bad_tag == 'contradictory':
            row0['water_subcooling_margin']['B']['diagnostic_error'] = 'bogus'
        bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
        before_batch_bytes = bp.read_bytes()

        with pytest.raises(ValueError, match='water_subcooling_margin'):
            opt.resume_parametric_optimization(
                src / 'optimization.json', output_dir=dst, control=stub_ctrl, workers=1,
            )
        assert not dst.exists()

        # Direct multi_condition resume MUST also reject BEFORE first publish modifies batch.json.
        saved_inputs = json.loads((src / 'design_0002' / 'batch-input.json').read_text(encoding='utf-8'))
        req_conds = [
            (
                item['condition_id'],
                mc.saved_condition_config(item, prepared_grid=True),
                float(item['mass_flow_A_kg_s']),
                float(item['mass_flow_B_kg_s']),
            )
            for item in saved_inputs
        ]
        with pytest.raises(ValueError, match='water_subcooling_margin'):
            real_batch(
                req_conds,
                output_dir=src / 'design_0002',
                control=stub_ctrl,
                workers=1,
                resume_saved=True,
                allow_low_re_corners=bool(bdoc.get('allow_low_re_corners', False)),
                max_low_re_heat_share=float(bdoc.get('max_low_re_heat_share', 0.05)),
                allow_df_speed_admission=bool(bdoc.get('allow_df_speed_admission', False)),
                allow_calibration_transfer=bool(bdoc.get('allow_calibration_transfer', False)),
                mid_solve_checkpoint=False,
                low_re_eligibility_cap=float(bdoc.get('max_low_re_heat_share', 0.05)),
                include_low_re_margin=bool(bdoc.get('allow_low_re_corners', False)),
                collect_water_subcooling_margin=True,
            )
        assert bp.read_bytes() == before_batch_bytes

    # 2. Clean original resumes with preserved 7 K margin and exact reproducible BO candidate.
    src_clean1 = tmp_path / f'h1_src_{method_name}_clean1'
    src_clean2 = tmp_path / f'h1_src_{method_name}_clean2'
    dst_clean1 = tmp_path / f'h1_dst_{method_name}_clean1'
    dst_clean2 = tmp_path / f'h1_dst_{method_name}_clean2'
    shutil.copytree(ck, src_clean1)
    shutil.copytree(ck, src_clean2)
    rep1 = opt.resume_parametric_optimization(
        src_clean1 / 'optimization.json', output_dir=dst_clean1, control=stub_ctrl, workers=1,
    )
    rep2 = opt.resume_parametric_optimization(
        src_clean2 / 'optimization.json', output_dir=dst_clean2, control=stub_ctrl, workers=1,
    )
    assert rep1['status'] == 'completed'
    assert opt.validate_completed_parametric_archive(dst_clean1)['status'] == 'completed'
    res_row = json.loads((dst_clean1 / 'design_0002' / 'batch.json').read_text(encoding='utf-8'))['conditions'][0]
    assert res_row['recovery_mode'] == 'failed_copy'
    assert res_row['water_subcooling_margin']['B']['margin_min_lo_K'] == pytest.approx(7.0, abs=0.05)
    if method_name == 'qlognehvi':
        assert 'water_subcooling:C1.B' in rep1['proposals'][0]['failure_margin_channels']
        assert rep1['proposals'][0]['x_decisions'] == rep2['proposals'][0]['x_decisions']
        assert rep1['proposals'][0]['selected_log_p_usable'] == rep2['proposals'][0]['selected_log_p_usable']

    # 3. Valid diagnostic_unavailable and explicit side-level None still resume cleanly.
    for valid_tag in ('side_none', 'diag_unavailable'):
        src_v = tmp_path / f'h1_src_{method_name}_{valid_tag}'
        dst_v = tmp_path / f'h1_dst_{method_name}_{valid_tag}'
        shutil.copytree(ck, src_v)
        bp = src_v / 'design_0002' / 'batch.json'
        bdoc = json.loads(bp.read_text(encoding='utf-8'))
        if valid_tag == 'side_none':
            bdoc['conditions'][0]['water_subcooling_margin'] = {'A': None, 'B': None}
        else:
            bdoc['conditions'][0]['water_subcooling_margin'] = {
                'A': None,
                'B': {
                    'status': 'diagnostic_unavailable',
                    'margin_min_lo_K': None,
                    'margin_min_hi_K': None,
                    'diagnostic_error': 'supercritical water pressure',
                },
            }
        bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
        rep_v = opt.resume_parametric_optimization(
            src_v / 'optimization.json', output_dir=dst_v, control=stub_ctrl, workers=1,
        )
        assert rep_v['status'] == 'completed'
        assert opt.validate_completed_parametric_archive(dst_v)['status'] == 'completed'


def test_hardening_pr4d_r4_h1_not_run_condition_needs_no_water_margin_on_resume(tmp_path, monkeypatch):
    """PR 4d r4 H1: Resume does not require water_subcooling_margin on running/not_run conditions of a paused batch."""
    import shutil
    from tm1.applications.optimization import multi_condition as mc

    cfg = _air_water_3d_config()
    conds = [('C1', cfg, 0.877528, 12.0), ('C2', cfg, 0.950000, 13.0)]
    req = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {
            'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0},
            'C2': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0},
        },
    }

    def _handler(i, cs, root, kw):
        return _completed_batch_result(
            cs,
            lambda cid, c, ma, mb: {'Q_cold': 70000.0 + 3000.0 * i, 'dP_A': 12000.0, 'dP_B': 6000.0},
            water_margin_fn=lambda cid, c, ma, mb: {'A': None, 'B': _make_water_margin_entry(17.0, stage=None)},
        )

    _patch_fake_compact_batch(monkeypatch, _handler)
    fake_batch = opt.evaluate_compact_condition_batch

    def _pause_with_not_run(cs, *, output_dir, **kw):
        root_p = Path(output_dir)
        if root_p.name != 'design_0001' or kw.get('resume_saved'):
            return fake_batch(cs, output_dir=root_p, **kw)
        fake_batch(cs, output_dir=root_p, **kw)
        bp = root_p / 'batch.json'
        bdoc = json.loads(bp.read_text(encoding='utf-8'))
        bdoc['status'] = 'paused'
        bdoc['conditions'][0]['status'] = 'failed'
        bdoc['conditions'][0]['stage'] = 'qualification'
        bdoc['conditions'][0]['failure_kind'] = 'applicability'
        bdoc['conditions'][0]['reason'] = 'ValueError: optimization qualification failed: applicability'
        bdoc['conditions'][0]['water_subcooling_margin'] = {'A': None, 'B': _make_water_margin_entry(7.0, stage=None)}
        bdoc['conditions'][1]['status'] = 'not_run'
        bdoc['conditions'][1].pop('water_subcooling_margin', None)
        bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
        raise opt.PausedRun(bp)

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', _pause_with_not_run)
    ck = tmp_path / 'h1_2cond_ck'
    with pytest.raises(opt.PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=ck,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements=req,
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=7,
            workers=1,
        )

    # Clean checkpoint (C1 failed with 7 K, C2 not_run without water_subcooling_margin) MUST resume cleanly.
    dst_ok = tmp_path / 'h1_2cond_ok'
    rep_ok = opt.resume_parametric_optimization(ck / 'optimization.json', output_dir=dst_ok, workers=1)
    assert rep_ok['status'] == 'completed'
    assert opt.validate_completed_parametric_archive(dst_ok)['status'] == 'completed'

    # Removing water_subcooling_margin from C1 (failed) MUST be rejected before creating output_dir.
    src_bad = tmp_path / 'h1_2cond_bad_src'
    dst_bad = tmp_path / 'h1_2cond_bad_dst'
    shutil.copytree(ck, src_bad)
    bp = src_bad / 'design_0001' / 'batch.json'
    bdoc = json.loads(bp.read_text(encoding='utf-8'))
    bdoc['conditions'][0].pop('water_subcooling_margin')
    bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='water_subcooling_margin'):
        opt.resume_parametric_optimization(src_bad / 'optimization.json', output_dir=dst_bad, workers=1)
    assert not dst_bad.exists()
    _ = mc
