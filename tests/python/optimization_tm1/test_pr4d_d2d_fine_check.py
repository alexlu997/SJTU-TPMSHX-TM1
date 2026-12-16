"""PR 4d automated tests for D2-D water-subcooling fine-check tiering, deferral protocol, and Astra r4 M1.

Runs in both the Base and BO environments without Torch or BoTorch.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import re
import shutil

import pytest

from tm1.applications.optimization import parametric_fine_check as pfc
from tm1.applications.optimization import parametric_optimizer as opt
from tm1.applications.optimization.parametric_space import build_parametric_space
from tm1.data_types.compute_config import (
    ComputeConfig,
    FluidConfig,
    GeometryConfig,
    SolverConfig,
)

from tests.python.optimization_tm1.test_parametric_fine_check import (
    _make_fc_entry,
    _make_history_row,
    _write_fake_batch,
)


def _air_water_config(*, Nx: int = 8, Ny: int = 6, Nz: int = 4) -> ComputeConfig:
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
        df_mode='cfd_smooth',
    )


def _wm_entry(margin_lo: float | None, *, stage: str | None = 'raw_coarse') -> dict:
    if margin_lo is None:
        d = {
            'margin_min_lo_K': None,
            'margin_min_hi_K': None,
            'bracket_width_K': None,
            'tmax_K': None,
            'p_at_tmax_Pa': None,
            'p_min_Pa': None,
            'pressure_field': 'P_report_B',
            'status': 'diagnostic_unavailable',
            'diagnostic_error': 'unavailable',
        }
    else:
        d = {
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
        d['stage'] = stage
    return d


def _build_completed_water_study(
    study_dir: Path,
    *,
    designs: list[dict],
    k_fine: int = 3,
    max_extra_after_flips: int = 0,
    formal: bool = True,
) -> tuple[Path, dict]:
    """Create a complete, strictly auditable PR 4d water study directory with given designs.

    Each item in ``designs`` specifies:
      - ``x``: [L_dom_m, H_dom_m, Lz_m]
      - ``Q_cold``: float (W)
      - ``dP_A``: float (Pa)
      - ``dP_B``: float (Pa)
      - ``margin_K``: float | None (raw coarse water subcooling margin on C1.B)
      - optional ``formal``: bool (overrides default)
      - optional ``exploration``: bool
    """
    study_dir.mkdir(parents=True, exist_ok=True)
    cfg = _air_water_config(Nx=8, Ny=6, Nz=4)
    conds = [('C1', cfg, 0.877528, 12.0)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    space = build_parametric_space(
        conds,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.75, 1.25), (0.40, 0.60), (0.40, 0.60)),
        port_template='full_open',
        arrangement='cross',
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
    )
    policy = {
        'allow_nu_re_extrapolation': False,
        'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0,
        'allow_df_speed_admission': False,
        'allow_calibration_transfer': False,
    }
    fc_cfg = pfc.normalize_fine_check_config({
        'enabled': True,
        'k_fine': k_fine,
        'max_extra_after_flips': max_extra_after_flips,
    })

    frozen_in = {
        'format': 'optimization_parametric_v1',
        'method': 'sobol',
        'failure_model': 'none',
        'layer1_prescreen_policy': space.layer1_prescreen_policy(),
        'seed': 7,
        'n_init': len(designs),
        'n_iter': 0,
        'q_batch': 1,
        'ref_point': [0.95, -1.05],
        'allow_nu_re_extrapolation': False,
        'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0,
        'allow_df_speed_admission': False,
        'allow_calibration_transfer': False,
        'failure_exclusion_radius': 0.02,
        'max_consecutive_failures': 5,
        'parametric_space': space.to_dict(),
        'parametric_requirements': {
            'objective_mode': 'pareto_q_dp',
            'conditions': limits,
        },
        'conditions': [
            {
                'condition_id': 'C1',
                'config': cfg.to_dict(),
                'mass_flow_A_kg_s': 0.877528,
                'mass_flow_B_kg_s': 12.0,
            }
        ],
        'initial_designs': [[float(v) for v in s['x']] for s in designs],
        'fine_check_config': fc_cfg,
    }
    (study_dir / 'optimization-input.json').write_text(
        json.dumps(frozen_in, indent=2) + '\n', encoding='utf-8',
    )

    history = []
    for idx, spec in enumerate(designs):
        x = [float(v) for v in spec['x']]
        params = space.decode_decision(x)
        cond_cfgs = space.build_condition_configs(x)
        is_formal = bool(spec.get('formal', formal))
        is_expl = bool(spec.get('exploration', not is_formal))
        margin_k = spec.get('margin_K')
        if 'water_margin_B' in spec:
            wm_b = deepcopy(spec['water_margin_B'])
        else:
            wm_b = _wm_entry(margin_k, stage=None) if margin_k is not None else None
        wm_batch = {'C1': {'A': None, 'B': wm_b}}
        bdir = study_dir / f'design_{idx:04d}'
        _write_fake_batch(
            bdir,
            cond_cfgs,
            metrics_fn=lambda cid, c, ma, mb, s=spec: {
                'Q_hot': float(s['Q_cold']),
                'Q_cold': float(s['Q_cold']),
                'dP_A': float(s['dP_A']),
                'dP_B': float(s['dP_B']),
            },
            formal=is_formal,
            exploration=is_expl,
            low_re_share=({'A': 0.0, 'B': 0.02} if is_expl else None),
            policy=policy,
            water_margins=wm_batch,
        )
        ev = pfc._load_batch_evidence(
            bdir,
            pfc._reconstruct_space_and_policy(frozen_in)[1],
            ('C1',),
            policy,
            label=f'coarse {idx}',
            expected_grid=space.coarse_grid,
            expected_inputs=cond_cfgs,
        )
        row = {
            'index': idx,
            'iteration': 0,
            'phase': 'initial',
            'x_decision': x,
            'params': params,
            'directory': f'design_{idx:04d}',
            'status': 'completed',
            'reason': None,
            'objectives': ev['objectives'],
            'constraint_checks': ev['constraint_checks'],
            'feasible': bool(ev['stage_summary']['constraints_passed']),
            'coarse_formal_eligible': is_formal,
            'coarse_exploration_eligible': is_expl,
            'point_verification_status': 'pending_fine_check',
            'condition_eligibility': {p['condition_id']: p['eligibility'] for p in ev['policy_rows']},
            'water_subcooling_margin': pfc._annotate_water_margin_stage(ev['water_subcooling_margin'], 'raw_coarse'),
        }
        history.append(row)

    record = {
        'format': 'optimization_parametric_v1',
        'status': 'completed',
        'stop_reason': None,
        'stage': 'completed',
        'method': 'sobol',
        'failure_model': 'none',
        'layer1_prescreen_policy': space.layer1_prescreen_policy(),
        'objective_mode': 'pareto_q_dp',
        'seed': 7,
        'n_init': len(designs),
        'n_iter': 0,
        'q_batch': 1,
        'ref_point': [0.95, -1.05],
        'n_evaluated': len(designs),
        'n_usable': len(designs),
        'n_failed': 0,
        'allow_nu_re_extrapolation': False,
        'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0,
        'allow_df_speed_admission': False,
        'allow_calibration_transfer': False,
        'failure_exclusion_radius': 0.02,
        'max_consecutive_failures': 5,
        'parametric_space': space.to_dict(),
        'parametric_requirements': frozen_in['parametric_requirements'],
        'conditions': frozen_in['conditions'],
        'initial_designs': frozen_in['initial_designs'],
        'analytic_prescreen': {
            'initial': {
                'seed_tested': 0,
                'sobol_tested': len(designs),
                'seed_excluded_analytic': 0,
                'sobol_excluded_analytic': 0,
                'rejection_counts': opt._empty_stage_rejection_counts(),
                'exclusion_ratio': 0.0,
            },
            'iterations': [],
            'total_tested': len(designs),
            'total_excluded_analytic': 0,
            'rejection_counts': opt._empty_stage_rejection_counts(),
            'analytic_exclusion_ratio': 0.0,
        },
        'failure_model_summary': opt._summarize_failure_model('none', []),
        'fine_check_config': fc_cfg,
        'fine_checks': {},
        'auto_fine_check_deferrals': {},
        'recommendation_revision': 0,
        'history': history,
        'proposals': [],
    }
    pfc.apply_parametric_recommendations(record)
    (study_dir / 'optimization.json').write_text(
        json.dumps(record, indent=2) + '\n', encoding='utf-8',
    )
    pfc.audit_fine_check_evidence(study_dir, record, frozen=frozen_in, strict=True)
    return study_dir, record


# ---------------------------------------------------------------------------
# 1. Astra r4 M1: Tier-1 representative ranking retains passed Tier-1 points
# ---------------------------------------------------------------------------


def test_pr4d_d2d_m1_retains_passed_tier1_representatives_f1_sequence(tmp_path, monkeypatch):
    """Astra r4 M1: F-1 front [0,2,6,10,16,18,19] must check [2, 16, 19] (NOT [2, 10, 19]), incl. pause/resume after #2."""
    # Exact 7-point non-dominated front at indices [0, 2, 6, 10, 16, 18, 19] with U increasing as R increases:
    #   #2  is min-R (R=0.50, U=1.06)
    #   #10 is 2nd-min-R (R=0.56, U=1.124428)
    #   #19 is nearest-ideal knee (R=0.62, U=1.138)
    #   #16 is max-U (R=0.92, U=1.151005)
    #   #0, #6, #18 are other front points.
    # All other indices 0..19 are strictly dominated by #2/#19/#16!
    front_specs = {
        2:  (1.060000, 0.50),
        10: (1.124428, 0.56),
        19: (1.138000, 0.62),
        0:  (1.142000, 0.70),
        6:  (1.146000, 0.78),
        18: (1.149000, 0.85),
        16: (1.151005, 0.92),
    }
    designs = []
    for idx in range(20):
        u_val, r_val = front_specs.get(idx, (1.01, 0.98))
        designs.append({
            'x': [0.80 + 0.015 * idx, 0.45, 0.45],  # exact 1 mm grid -> same_as_raw=True for speed
            'Q_cold': u_val * 65000.0,
            'dP_A': r_val * 25000.0,
            'dP_B': 6000.0,
            'margin_K': 22.0,  # all Tier 1 (>= 15 K)
            'formal': False,
            'exploration': True,
        })

    study_dir, rec = _build_completed_water_study(
        tmp_path / 'f1_m1_study', designs=designs, k_fine=3, max_extra_after_flips=0, formal=False,
    )
    assert rec['coarse_pareto_indices'] == [0, 2, 6, 10, 16, 18, 19]

    # Verify select_representative_points on the 7-point front returns [2, 16, 19].
    assert pfc.select_representative_points(rec['history'], [0, 2, 6, 10, 16, 18, 19], k_target=3, objective_mode='pareto_q_dp') == [2, 16, 19]

    # Patch pfc.evaluate_compact_condition_batch so fine solves match coarse metrics identically (no flips) & >= 20 K.
    checked_order: list[int] = []
    policy = {
        'allow_nu_re_extrapolation': False, 'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0, 'allow_df_speed_admission': False, 'allow_calibration_transfer': False,
    }

    def _fake_fine(batch_conds, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = 'coarse' in out_p.name
        m_idx = re.search(r'(?:coarse|design)_(\d+)', out_p.name)
        assert m_idx is not None, out_p.name
        d_idx = int(m_idx.group(1))
        if not is_rc:
            checked_order.append(d_idx)
        spec = designs[d_idx]
        return _write_fake_batch(
            out_p, batch_conds,
            metrics_fn=lambda cid, c, ma, mb, s=spec: {
                'Q_hot': float(s['Q_cold']), 'Q_cold': float(s['Q_cold']),
                'dP_A': float(s['dP_A']), 'dP_B': float(s['dP_B']),
            },
            formal=False, exploration=True, low_re_share={'A': 0.0, 'B': 0.02},
            policy=policy, water_margins={'C1': {'A': None, 'B': _wm_entry(21.0, stage=None)}},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fake_fine)

    # Pause immediately after #2 commits (1st fine check), then resume!
    paused_once = {'done': False}

    def _pause_after_first():
        if not paused_once['done'] and len(checked_order) == 1:
            rec_now = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
            if len(rec_now.get('fine_checks') or {}) == 1:
                paused_once['done'] = True
                return True
        return False

    with pytest.raises(opt.PausedRun):
        pfc.run_automatic_fine_checks(study_dir, fine_check={'enabled': True, 'k_fine': 3, 'max_extra_after_flips': 0}, pause_check=_pause_after_first, workers=1)
    assert checked_order == [2]

    # Resume automatic fine checks -> MUST select #16 next, then #19 (NOT #10)!
    final_rec = pfc.run_automatic_fine_checks(study_dir, fine_check={'enabled': True, 'k_fine': 3, 'max_extra_after_flips': 0}, workers=1)
    assert checked_order == [2, 16, 19], f'Astra r4 M1 regression: got {checked_order}, expected [2, 16, 19]'
    assert final_rec['recommendation_revision'] == 3
    assert final_rec['fine_check_summary']['auto_checks_attempted'] == 3
    assert final_rec['fine_check_summary']['auto_fine_checks_attempted'] == 3
    assert final_rec['fine_check_summary']['auto_deferrals_count'] == 0
    assert sorted(int(k) for k in final_rec['fine_checks']) == [2, 16, 19]
    pfc.audit_fine_check_evidence(study_dir, final_rec, strict=True)


# ---------------------------------------------------------------------------
# 2. Tier-1 counts (0, 1, 2, >=3), missing margin sorts last, and Tier-2 fallback
# ---------------------------------------------------------------------------


def test_pr4d_d2d_tier1_counts_0_1_2_ge3_missing_margin_last_and_tier2_fallback():
    """Verify _select_next_auto_candidate across 0/1/2/>=3 Tier-1 points, missing margin last, and Tier-2 fallback."""
    cfg = _air_water_config()
    space = build_parametric_space(
        [('C1', cfg, 0.877528, 12.0)],
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.75, 1.25), (0.40, 0.60), (0.40, 0.60)),
        port_template='full_open', arrangement='cross',
    )

    def _row_w(idx: int, u: float, r: float, margin: float | None) -> dict:
        row = _make_history_row(idx, U=u, R=r, formal=True)
        row['water_subcooling_margin'] = {'C1': {'A': None, 'B': _wm_entry(margin)}}
        return row

    # Case 0: 0 Tier-1 points (all < 15 K or None) -> descending finite margin, None strictly LAST!
    rec0 = {
        'objective_mode': 'pareto_q_dp',
        'history': [
            _row_w(0, 1.05, 0.50, None),   # missing margin -> must sort LAST even though lowest R!
            _row_w(1, 1.10, 0.60, 0.5),    # lowest finite margin
            _row_w(2, 1.15, 0.70, 12.0),   # highest finite margin -> MUST pick first!
            _row_w(3, 1.20, 0.80, 8.0),    # 2nd highest finite margin
        ],
        'fine_checks': {},
        'auto_fine_check_deferrals': {},
    }
    assert pfc._select_next_auto_candidate(rec0, space, k_fine=3, objective_mode='pareto_q_dp') == (2, False)
    rec0['fine_checks']['2'] = _make_fc_entry(2, status='flipped', U=1.15, R=0.70)
    assert pfc._select_next_auto_candidate(rec0, space, k_fine=3, objective_mode='pareto_q_dp') == (3, False)
    rec0['fine_checks']['3'] = _make_fc_entry(3, status='flipped', U=1.20, R=0.80)
    assert pfc._select_next_auto_candidate(rec0, space, k_fine=3, objective_mode='pareto_q_dp') == (1, False)
    rec0['fine_checks']['1'] = _make_fc_entry(1, status='flipped', U=1.10, R=0.60)
    assert pfc._select_next_auto_candidate(rec0, space, k_fine=3, objective_mode='pareto_q_dp') == (0, False)

    # Case 1: 1 Tier-1 point (idx 2) + 2 Tier-2 points (idx 0, 1).
    rec1 = {
        'objective_mode': 'pareto_q_dp',
        'history': [
            _row_w(0, 1.05, 0.50, 10.0),
            _row_w(1, 1.10, 0.60, 14.0),
            _row_w(2, 1.15, 0.70, 18.0),
        ],
        'fine_checks': {},
        'auto_fine_check_deferrals': {},
    }
    assert pfc._select_next_auto_candidate(rec1, space, k_fine=3, objective_mode='pareto_q_dp') == (2, False)
    # If that single Tier-1 point passes -> STOP (do NOT enter Tier 2)!
    rec1_pass = deepcopy(rec1)
    rec1_pass['fine_checks']['2'] = _make_fc_entry(2, status='passed_formal', U=1.15, R=0.70)
    assert pfc._select_next_auto_candidate(rec1_pass, space, k_fine=3, objective_mode='pareto_q_dp') == (None, False)
    # If that single Tier-1 point flips -> fall back to Tier 2 descending margin (idx 1 @ 14 K)!
    rec1_flip = deepcopy(rec1)
    rec1_flip['fine_checks']['2'] = _make_fc_entry(2, status='flipped', U=1.15, R=0.70)
    assert pfc._select_next_auto_candidate(rec1_flip, space, k_fine=3, objective_mode='pareto_q_dp') == (1, False)

    # Case 2: 2 Tier-1 points (idx 1, 2) + 1 Tier-2 point (idx 0).
    rec2 = {
        'objective_mode': 'pareto_q_dp',
        'history': [
            _row_w(0, 1.05, 0.50, 12.0),
            _row_w(1, 1.10, 0.60, 16.0),
            _row_w(2, 1.20, 0.70, 20.0),
        ],
        'fine_checks': {},
        'auto_fine_check_deferrals': {},
    }
    assert pfc._select_next_auto_candidate(rec2, space, k_fine=3, objective_mode='pareto_q_dp') == (1, True)
    rec2['fine_checks']['1'] = _make_fc_entry(1, status='passed_formal', U=1.10, R=0.60)
    assert pfc._select_next_auto_candidate(rec2, space, k_fine=3, objective_mode='pareto_q_dp') == (2, False)
    rec2['fine_checks']['2'] = _make_fc_entry(2, status='passed_formal', U=1.20, R=0.70)
    # Both Tier-1 passed -> stop without touching Tier 2 idx 0!
    assert pfc._select_next_auto_candidate(rec2, space, k_fine=3, objective_mode='pareto_q_dp') == (None, False)


# ---------------------------------------------------------------------------
# 3. Full D2-D deferral protocol: 2 drops, 4th drop via flip, priority, pause, on-demand, stale & audit
# ---------------------------------------------------------------------------


def test_pr4d_d2d_deferral_protocol_two_drops_pause_ondemand_stale_and_tamper_audit(tmp_path, monkeypatch):
    """Two Tier-1 drops (1st defers, pause/resume, 2nd runs fine), on-demand on deferred, stale rev, tamper audit."""
    # Non-round x values so same_as_raw=False -> rounded_coarse solves separately!
    designs = [
        {'x': [0.8504, 0.4504, 0.4504], 'Q_cold': 70000.0, 'dP_A': 12000.0, 'dP_B': 6000.0, 'margin_K': 18.0},
        {'x': [1.0504, 0.5004, 0.5004], 'Q_cold': 82000.0, 'dP_A': 18000.0, 'dP_B': 6000.0, 'margin_K': 17.0},
    ]
    study_dir, _ = _build_completed_water_study(
        tmp_path / 'defer_two', designs=designs, k_fine=2, max_extra_after_flips=0, formal=True,
    )
    policy = {
        'allow_nu_re_extrapolation': False, 'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0, 'allow_df_speed_admission': False, 'allow_calibration_transfer': False,
    }
    stage_log: list[tuple[int, str]] = []

    def _fake_batch(batch_conds, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = 'coarse' in out_p.name
        m_idx = re.search(r'(?:coarse|design)_(\d+)', out_p.name)
        assert m_idx is not None, out_p.name
        d_idx = int(m_idx.group(1))
        stage_log.append((d_idx, 'rc' if is_rc else 'fine'))
        spec = designs[d_idx]
        # Both designs drop from raw >= 17 K to rounded_coarse = 11.0 K (< 15 K), cleanly (no flip)!
        return _write_fake_batch(
            out_p, batch_conds,
            metrics_fn=lambda cid, c, ma, mb, s=spec: {
                'Q_hot': float(s['Q_cold']), 'Q_cold': float(s['Q_cold']),
                'dP_A': float(s['dP_A']), 'dP_B': float(s['dP_B']),
            },
            formal=True, exploration=False, policy=policy,
            water_margins={'C1': {'A': None, 'B': _wm_entry(11.0, stage=None)}},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fake_batch)

    # Pause right after deferral 0 commits (recommendation_revision == 1).
    paused_flag = {'hit': False}

    def _pause_after_def():
        if not paused_flag['hit']:
            doc = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
            if len(doc.get('auto_fine_check_deferrals') or {}) == 1:
                paused_flag['hit'] = True
                return True
        return False

    with pytest.raises(opt.PausedRun):
        pfc.run_automatic_fine_checks(study_dir, fine_check={'enabled': True, 'k_fine': 2, 'max_extra_after_flips': 0}, pause_check=_pause_after_def, workers=1)

    doc_after_def = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
    assert stage_log == [(0, 'rc')]  # fine solve skipped on deferral!
    assert doc_after_def['recommendation_revision'] == 1
    assert doc_after_def['fine_check_summary']['auto_checks_attempted'] == 1
    assert doc_after_def['fine_check_summary']['auto_fine_checks_attempted'] == 0
    assert doc_after_def['fine_check_summary']['auto_deferrals_count'] == 1
    assert doc_after_def['fine_check_summary']['auto_deferred_indices'] == [0]
    assert doc_after_def['fine_checks'] == {}
    assert doc_after_def['history'][0]['point_verification_status'] == 'pending_fine_check'
    pfc.audit_fine_check_evidence(study_dir, doc_after_def, strict=True)

    # Concurrent stale revision check (expected_revision=0 while study is at 1).
    with pytest.raises(pfc.StaleRecommendationError):
        pfc.verify_parametric_design(study_dir, 0, expected_revision=0, workers=1)

    # Tamper tests on deferral evidence (copy dir so live study_dir stays intact).
    def_rel = doc_after_def['auto_fine_check_deferrals']['0']['record_file']
    tamper_val = tmp_path / 'defer_tamper_val'
    shutil.copytree(study_dir, tamper_val)
    djson = tamper_val / def_rel
    dd = json.loads(djson.read_text(encoding='utf-8'))
    dd['rounded_coarse_min_margin_lo_K'] = 9.0
    djson.write_text(json.dumps(dd, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(pfc.FineCheckEvidenceError):
        pfc.audit_fine_check_evidence(tamper_val, json.loads((tamper_val / 'optimization.json').read_text(encoding='utf-8')), strict=True)

    tamper_miss = tmp_path / 'defer_tamper_miss'
    shutil.copytree(study_dir, tamper_miss)
    (tamper_miss / def_rel).unlink()
    with pytest.raises(pfc.FineCheckEvidenceError):
        pfc.audit_fine_check_evidence(tamper_miss, json.loads((tamper_miss / 'optimization.json').read_text(encoding='utf-8')), strict=True)

    # Resume automatic fine checks: idx 0 stays deferred (never re-selected), idx 1 hits last-slot guard -> runs fine!
    res_auto = pfc.run_automatic_fine_checks(study_dir, fine_check={'enabled': True, 'k_fine': 2, 'max_extra_after_flips': 0}, workers=1)
    assert stage_log == [(0, 'rc'), (1, 'rc'), (1, 'fine')]
    assert res_auto['recommendation_revision'] == 2
    assert res_auto['fine_check_summary']['auto_checks_attempted'] == 2
    assert res_auto['fine_check_summary']['auto_fine_checks_attempted'] == 1
    assert res_auto['fine_check_summary']['auto_deferrals_count'] == 1
    assert res_auto['recommended_indices'] == [1]
    pfc.audit_fine_check_evidence(study_dir, res_auto, strict=True)

    # On-demand check on deferred design 0 succeeds and bumps revision to 3!
    res_od = pfc.verify_parametric_design(study_dir, 0, expected_revision=2, workers=1)
    assert res_od['recommendation_revision'] == 3
    assert sorted(int(k) for k in res_od['fine_checks']) == [0, 1]
    assert res_od['fine_checks']['0']['trigger'] == 'on_demand'
    assert sorted(res_od['recommended_indices']) == [0, 1]
    pfc.audit_fine_check_evidence(study_dir, res_od, strict=True)


def test_pr4d_d2d_fourth_consecutive_drop_last_slot_guard_and_rounded_coarse_priority(tmp_path, monkeypatch):
    """Test >3 consecutive drops via flip-added budget, plus rounded-coarse physical fail & flip exposing dominated Tier-1."""
    policy = {
        'allow_nu_re_extrapolation': False, 'allow_low_re_corners': True,
        'max_low_re_heat_share': 1.0, 'allow_df_speed_admission': False, 'allow_calibration_transfer': False,
    }

    # --- Part A: 5 Tier-1 front points, k_fine=3, max_extra_after_flips=1 -> 4 consecutive drops! ---
    # Drop 1 defers (1/3), Drop 2 defers (2/3), Drop 3 hits last-slot guard -> runs fine & FLIPS (allowed -> 4),
    # Drop 4 hits last-slot guard (3+1 == 4) -> runs fine & PASSES!
    designs_a = [
        {'x': [0.8004 + 0.08 * i, 0.4504, 0.4504], 'Q_cold': 68000.0 + 4000.0 * i, 'dP_A': 10000.0 + 2500.0 * i, 'dP_B': 6000.0, 'margin_K': 20.0}
        for i in range(5)
    ]
    dir_a, _ = _build_completed_water_study(
        tmp_path / 'drop_4_study', designs=designs_a, k_fine=3, max_extra_after_flips=1, formal=True,
    )
    fine_seen_a: list[int] = []

    def _fake_a(batch_conds, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = 'coarse' in out_p.name
        m_idx = re.search(r'(?:coarse|design)_(\d+)', out_p.name)
        assert m_idx is not None, out_p.name
        d_idx = int(m_idx.group(1))
        spec = designs_a[d_idx]
        if not is_rc:
            fine_seen_a.append(d_idx)
        # First fine solve flips (> 1% Q_cold drop), second fine solve passes cleanly!
        q_scale = 0.90 if (not is_rc and len(fine_seen_a) == 1) else 1.0
        return _write_fake_batch(
            out_p, batch_conds,
            metrics_fn=lambda cid, c, ma, mb, s=spec, qs=q_scale: {
                'Q_hot': float(s['Q_cold']) * qs, 'Q_cold': float(s['Q_cold']) * qs,
                'dP_A': float(s['dP_A']), 'dP_B': float(s['dP_B']),
            },
            formal=True, exploration=False, policy=policy,
            water_margins={'C1': {'A': None, 'B': _wm_entry(11.0, stage=None)}},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fake_a)
    rep_a = pfc.run_automatic_fine_checks(dir_a, fine_check={'enabled': True, 'k_fine': 3, 'max_extra_after_flips': 1}, workers=1)
    assert rep_a['fine_check_summary']['auto_deferrals_count'] == 2
    assert len(fine_seen_a) == 2
    assert rep_a['fine_check_summary']['auto_checks_attempted'] == 4
    assert rep_a['fine_check_summary']['auto_fine_checks_attempted'] == 2
    assert rep_a['recommendation_revision'] == 4
    assert len(rep_a['recommended_indices']) == 1
    pfc.audit_fine_check_evidence(dir_a, rep_a, strict=True)

    # --- Part B: Rounded-coarse priority (physical failure -> fine_failed_physical; flip -> flipped exposing dominated Tier-1) ---
    # idx 0 (front, min-R): rounded_coarse physical fail (not_converged) -> fine_failed_physical (+1 flip budget)
    # idx 1 (front, max-U): rounded_coarse metric/constraint flip (Q_cold < Q_min_W) AND margin < 15 K -> flipped (+1 flip budget),
    #                       exposing dominated idx 2 (Tier 1 @ 20 K) onto the active front!
    # idx 2 (initially dominated by idx 0 and idx 1): passes fine cleanly and becomes recommended!
    designs_b = [
        {'x': [0.8504, 0.4504, 0.4504], 'Q_cold': 75000.0, 'dP_A': 12000.0, 'dP_B': 6000.0, 'margin_K': 20.0},
        {'x': [1.0504, 0.5004, 0.5004], 'Q_cold': 85000.0, 'dP_A': 16000.0, 'dP_B': 6000.0, 'margin_K': 20.0},
        {'x': [0.9504, 0.4804, 0.4804], 'Q_cold': 72000.0, 'dP_A': 17000.0, 'dP_B': 6000.0, 'margin_K': 20.0},  # dominated by idx 0!
    ]
    dir_b, rec_b0 = _build_completed_water_study(
        tmp_path / 'priority_study', designs=designs_b, k_fine=2, max_extra_after_flips=2, formal=True,
    )
    assert rec_b0['formal_coarse_pareto_indices'] == [0, 1]  # idx 2 is initially dominated!

    def _fake_b(batch_conds, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = 'coarse' in out_p.name
        m_idx = re.search(r'(?:coarse|design)_(\d+)', out_p.name)
        assert m_idx is not None, out_p.name
        d_idx = int(m_idx.group(1))
        spec = designs_b[d_idx]
        if d_idx == 0 and is_rc:
            return _write_fake_batch(
                out_p, batch_conds,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 75000.0, 'Q_cold': 75000.0, 'dP_A': 12000.0, 'dP_B': 6000.0},
                formal=False, exploration=False, fail_stage='solve', fail_kind='not_converged',
                policy=policy, water_margins={'C1': {'A': None, 'B': None}},
            )
        if d_idx == 1 and is_rc:
            # Violates Q_min_W (65000 W) AND drops water margin < 15 K -> MUST classify as flipped, NEVER defer!
            return _write_fake_batch(
                out_p, batch_conds,
                metrics_fn=lambda cid, c, ma, mb: {'Q_hot': 55000.0, 'Q_cold': 55000.0, 'dP_A': 16000.0, 'dP_B': 6000.0},
                formal=True, exploration=False, policy=policy,
                water_margins={'C1': {'A': None, 'B': _wm_entry(10.0, stage=None)}},
            )
        return _write_fake_batch(
            out_p, batch_conds,
            metrics_fn=lambda cid, c, ma, mb, s=spec: {
                'Q_hot': float(s['Q_cold']), 'Q_cold': float(s['Q_cold']),
                'dP_A': float(s['dP_A']), 'dP_B': float(s['dP_B']),
            },
            formal=True, exploration=False, policy=policy,
            water_margins={'C1': {'A': None, 'B': _wm_entry(20.0, stage=None)}},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _fake_b)
    rep_b = pfc.run_automatic_fine_checks(dir_b, fine_check={'enabled': True, 'k_fine': 2, 'max_extra_after_flips': 2}, workers=1)
    assert rep_b['fine_check_summary']['auto_deferrals_count'] == 0
    assert rep_b['fine_checks']['0']['point_verification_status'] == 'fine_failed_physical'
    assert rep_b['fine_checks']['1']['point_verification_status'] == 'flipped'
    assert rep_b['fine_checks']['2']['point_verification_status'] == 'passed_formal'
    assert rep_b['recommended_indices'] == [2]
    assert rep_b['recommendation_revision'] == 3
    pfc.audit_fine_check_evidence(dir_b, rep_b, strict=True)


# ---------------------------------------------------------------------------
# 5. H3 regression: strict water margin audit, coarse fingerprint, and ranking binding
# ---------------------------------------------------------------------------


def test_pr4d_h3_strict_water_margin_audit_fingerprint_and_ranking_binding(tmp_path):
    """H3 regression: missing/null history or batch water_subcooling_margin fails strict audit and changes fingerprint."""
    specs = [
        {'x': [0.85, 0.45, 0.45], 'Q_cold': 72000.0, 'dP_A': 12000.0, 'dP_B': 6000.0, 'margin_K': 16.0},
        {'x': [1.05, 0.50, 0.48], 'Q_cold': 78000.0, 'dP_A': 16000.0, 'dP_B': 6000.0, 'margin_K': 17.0},
    ]
    study_dir, record = _build_completed_water_study(tmp_path / 'h3_study', designs=specs)
    frozen_doc = json.loads((study_dir / 'optimization-input.json').read_text(encoding='utf-8'))
    space, _, _, _ = pfc._reconstruct_space_and_policy(frozen_doc)
    # Clean study passes strict audit and returns audited_coarse_water_margins.
    audit_ok = pfc.audit_fine_check_evidence(study_dir, record, strict=True)
    assert audit_ok['valid'] is True
    assert set(audit_ok['audited_coarse_water_margins'].keys()) == {0, 1}
    fp_orig = pfc._study_coarse_fingerprint(study_dir / 'optimization-input.json', record)

    # 1. Deleting history[0]['water_subcooling_margin'] while leaving batch.json intact MUST fail strict audit
    #    and change _study_coarse_fingerprint!
    rec_del = deepcopy(record)
    rec_del['history'][0].pop('water_subcooling_margin')
    assert pfc._study_coarse_fingerprint(study_dir / 'optimization-input.json', rec_del) != fp_orig
    with pytest.raises(pfc.FineCheckEvidenceError, match='water_subcooling_margin'):
        pfc.audit_fine_check_evidence(study_dir, rec_del, strict=True)

    # 2. Setting history[0]['water_subcooling_margin'] = None (whole-item null) MUST fail strict audit!
    rec_null = deepcopy(record)
    rec_null['history'][0]['water_subcooling_margin'] = None
    assert pfc._study_coarse_fingerprint(study_dir / 'optimization-input.json', rec_null) != fp_orig
    with pytest.raises(pfc.FineCheckEvidenceError, match='water_subcooling_margin'):
        pfc.audit_fine_check_evidence(study_dir, rec_null, strict=True)

    # 3. Tampering history[0] margin value changes _study_coarse_fingerprint AND fails strict audit.
    rec_tamp = deepcopy(record)
    rec_tamp['history'][0]['water_subcooling_margin']['C1']['B']['margin_min_lo_K'] = 10.0
    assert pfc._study_coarse_fingerprint(study_dir / 'optimization-input.json', rec_tamp) != fp_orig
    with pytest.raises(pfc.FineCheckEvidenceError, match='water_subcooling_margin'):
        pfc.audit_fine_check_evidence(study_dir, rec_tamp, strict=True)

    # 4. Removing water_subcooling_margin from batch.json condition MUST fail strict audit (never fabricate None/None).
    bad_batch_dir = tmp_path / 'h3_bad_batch'
    shutil.copytree(study_dir, bad_batch_dir)
    b0_path = bad_batch_dir / 'design_0000' / 'batch.json'
    b0_doc = json.loads(b0_path.read_text(encoding='utf-8'))
    b0_doc['conditions'][0].pop('water_subcooling_margin')
    b0_path.write_text(json.dumps(b0_doc, indent=2) + '\n', encoding='utf-8')
    rec_bb = json.loads((bad_batch_dir / 'optimization.json').read_text(encoding='utf-8'))
    rec_bb['history'][0]['water_subcooling_margin'] = {'C1': {'A': None, 'B': None}}
    with pytest.raises(pfc.FineCheckEvidenceError, match='water_subcooling_margin'):
        pfc.audit_fine_check_evidence(bad_batch_dir, rec_bb, strict=True)

    # 5. Legitimate side-level None (e.g. non-water side A is None, or unavailable water side B is None) passes when batch matches!
    specs_side_none = [
        {'x': [0.85, 0.45, 0.45], 'Q_cold': 72000.0, 'dP_A': 12000.0, 'dP_B': 6000.0, 'margin_K': None},
        {'x': [1.05, 0.50, 0.48], 'Q_cold': 78000.0, 'dP_A': 16000.0, 'dP_B': 6000.0, 'margin_K': 17.0},
    ]
    dir_sn, rec_sn = _build_completed_water_study(tmp_path / 'h3_side_none', designs=specs_side_none)
    assert rec_sn['history'][0]['water_subcooling_margin'] == {'C1': {'A': None, 'B': None}}
    assert pfc.audit_fine_check_evidence(dir_sn, rec_sn, strict=True)['valid'] is True

    # 6. Verified water margins passed into _select_next_auto_candidate govern ranking over raw history.
    cand_verified, has_other_v = pfc._select_next_auto_candidate(
        rec_del, space, k_fine=3, objective_mode='pareto_q_dp',
        verified_water_margins=audit_ok['audited_coarse_water_margins'],
    )
    assert (cand_verified, has_other_v) == (0, True)


# ---------------------------------------------------------------------------
# 6. M1 regression: Tier-2 ties preserve PR 4c representative order
# ---------------------------------------------------------------------------


def test_pr4d_m1_tier2_ties_preserve_pr4c_representative_order():
    """M1 regression: equal finite or all-missing Tier-2 margins keep PR 4c [0, 3, 2] representative order."""
    cfg = _air_water_config()
    space = build_parametric_space(
        [('C1', cfg, 0.877528, 12.0)],
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        port_template='full_open',
        arrangement='cross',
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
    )
    # Exact Astra r1 M1 4-point formal front: (U, R) = (1.05, 0.50), (1.06, 0.60), (1.16, 0.67), (1.20, 0.80).
    ur_points = [(1.05, 0.50), (1.06, 0.60), (1.16, 0.67), (1.20, 0.80)]

    def _run_sequence(margins_list: list[float | None]) -> list[int]:
        history = []
        for idx, ((u_val, r_val), m_val) in enumerate(zip(ur_points, margins_list, strict=True)):
            row = _make_history_row(idx, U=u_val, R=r_val, formal=True, exploration=False)
            row['water_subcooling_margin'] = {'C1': {'A': None, 'B': _wm_entry(m_val) if m_val is not None else None}}
            history.append(row)
        rec = {
            'objective_mode': 'pareto_q_dp',
            'history': history,
            'fine_checks': {},
            'auto_fine_check_deferrals': {},
        }
        picked: list[int] = []
        for _ in range(3):
            nxt, _ = pfc._select_next_auto_candidate(rec, space, k_fine=3, objective_mode='pareto_q_dp')
            if nxt is None:
                break
            picked.append(nxt)
            rec['fine_checks'][str(nxt)] = _make_fc_entry(
                nxt, status='passed_formal', U=ur_points[nxt][0], R=ur_points[nxt][1],
            )
        return picked

    # 1. Baseline all 16 K (Tier 1): PR 4c representative order [0, 3, 2].
    assert _run_sequence([16.0, 16.0, 16.0, 16.0]) == [0, 3, 2]
    # 2. All 12 K (Tier 2 equal finite margin): MUST keep [0, 3, 2], NOT [0, 1, 2]!
    assert _run_sequence([12.0, 12.0, 12.0, 12.0]) == [0, 3, 2]
    # 3. All missing (Tier 2 all None): MUST keep [0, 3, 2], NOT [0, 1, 2]!
    assert _run_sequence([None, None, None, None]) == [0, 3, 2]
    # 4. Unequal Tier-2 margins: strictly descending finite margin, missing last -> [1, 2, 0] (3 is None -> last).
    assert _run_sequence([10.0, 14.0, 12.0, None]) == [1, 2, 0]
    # 5. Mixed unequal + tie: idx 1 (14 K) passes first, then remaining 2 slots on {0, 2, 3} tied at 12 K pick [0, 3] (lowest R, highest U)!
    assert _run_sequence([12.0, 14.0, 12.0, 12.0]) == [1, 0, 3]


# ---------------------------------------------------------------------------
# 7. r2 H1 regression: water-margin producer structures and Tier-2 ordering
# ---------------------------------------------------------------------------


def test_pr4d_r2_h1_water_margin_validator_and_diagnostic_tier2_ordering(tmp_path, monkeypatch):
    """r2 H1 regression: accept exact 3 multi_condition.py structures, reject unknown/contradictory, keep diagnostic last in Tier 2."""
    from functools import partial
    from types import SimpleNamespace
    import numpy as np
    from tm1.applications.optimization import multi_condition as mc

    # 1. Exact producer diagnostic_unavailable via real Stage-1 scan exhaustion (t_max_scan=350 K).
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

    # 2. Direct validator checks: accept exact 3 producer structures, reject unknown or contradictory entries.
    pfc._validate_water_margin_side_entry(None, 'ok_none')
    pfc._validate_water_margin_side_entry(_wm_entry(14.0, stage=None), 'ok_avail')
    pfc._validate_water_margin_side_entry(real_diag_wm['B'], 'ok_diag')

    bad_entries = [
        ('non_boiling_diagnostic_never_produced', {'status': 'non_boiling_diagnostic', 'margin_min_lo_K': None}),
        ('unknown_status', {'status': 'bogus_status', 'margin_min_lo_K': None}),
        ('missing_status', {'margin_min_lo_K': 12.0}),
        ('avail_none_lo', {'status': 'available', 'margin_min_lo_K': None, 'diagnostic_error': None}),
        ('avail_nan_lo', {'status': 'available', 'margin_min_lo_K': float('nan'), 'diagnostic_error': None}),
        ('avail_bool_lo', {'status': 'available', 'margin_min_lo_K': True, 'diagnostic_error': None}),
        ('avail_hi_lt_lo', {'status': 'available', 'margin_min_lo_K': 12.0, 'margin_min_hi_K': 11.0, 'diagnostic_error': None}),
        ('avail_with_err', {'status': 'available', 'margin_min_lo_K': 12.0, 'diagnostic_error': 'should be None'}),
        ('diag_with_lo', {'status': 'diagnostic_unavailable', 'margin_min_lo_K': 10.0, 'diagnostic_error': 'err'}),
        ('diag_with_hi', {'status': 'diagnostic_unavailable', 'margin_min_lo_K': None, 'margin_min_hi_K': 10.0, 'diagnostic_error': 'err'}),
        ('diag_empty_err', {'status': 'diagnostic_unavailable', 'margin_min_lo_K': None, 'diagnostic_error': '   '}),
        ('diag_none_err', {'status': 'diagnostic_unavailable', 'margin_min_lo_K': None, 'diagnostic_error': None}),
    ]
    for label, entry in bad_entries:
        with pytest.raises(ValueError):
            pfc._validate_water_margin_side_entry(entry, label)

    # 3. Real diagnostic_unavailable passes strict audit and ranks strictly LAST in Tier 2!
    specs_diag = [
        {'x': [0.80, 0.45, 0.45], 'Q_cold': 1.05 * 65000.0, 'dP_A': 0.50 * 25000.0, 'dP_B': 6000.0, 'water_margin_B': real_diag_wm['B']},
        {'x': [0.88, 0.45, 0.45], 'Q_cold': 1.12 * 65000.0, 'dP_A': 0.62 * 25000.0, 'dP_B': 6000.0, 'margin_K': 11.0},
        {'x': [0.96, 0.45, 0.45], 'Q_cold': 1.20 * 65000.0, 'dP_A': 0.78 * 25000.0, 'dP_B': 6000.0, 'margin_K': 14.0},
    ]
    study_dir, rec = _build_completed_water_study(tmp_path / 'h1_diag_tier2', designs=specs_diag, k_fine=3)
    audit = pfc.audit_fine_check_evidence(study_dir, rec, strict=True)
    assert audit['valid'] is True

    frozen = json.loads((study_dir / 'optimization-input.json').read_text(encoding='utf-8'))
    space, *_ = pfc._reconstruct_space_and_policy(frozen)
    picked: list[int] = []
    rec_sim = deepcopy(rec)
    for _ in range(3):
        nxt, _ = pfc._select_next_auto_candidate(
            rec_sim, space, k_fine=3, objective_mode='pareto_q_dp',
            verified_water_margins=audit['audited_coarse_water_margins'],
        )
        assert nxt is not None
        picked.append(nxt)
        u_val = float(rec_sim['history'][nxt]['objectives']['U'])
        r_val = float(rec_sim['history'][nxt]['objectives']['R'])
        rec_sim['fine_checks'][str(nxt)] = _make_fc_entry(nxt, status='passed_formal', U=u_val, R=r_val)
    # 14.0 K (idx 2) -> 11.0 K (idx 1) -> diagnostic_unavailable (idx 0, strictly last).
    assert picked == [2, 1, 0]


# ---------------------------------------------------------------------------
# 8. r2 H2 regression: Tier-2 duplicate (U, R) top group continues to lower groups
# ---------------------------------------------------------------------------


def test_pr4d_r2_h2_tier2_duplicate_ur_group_continues_to_lower_groups(tmp_path, monkeypatch):
    """r2 H2 regression: when top Tier-2 group has duplicate (U, R) with passed point, continue to lower groups."""
    from tm1.applications.optimization.parametric_optimizer import PausedRun

    # Exact Astra r2 ties.py / ties_disk.py 4-point formal front:
    # points 0 & 1 share identical (U, R) = (1.05, 0.50) and top margin 14.0 K.
    vals = [(1.05, 0.50), (1.05, 0.50), (1.16, 0.67), (1.20, 0.80)]
    cfg = _air_water_config()
    space = build_parametric_space(
        [('C1', cfg, 0.877528, 12.0)],
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.75, 1.25), (0.40, 0.60), (0.40, 0.60)),
        port_template='full_open',
        arrangement='cross',
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
    )

    # 1. Pure selector checks: [14,14,12,10], [14,14,12,12], and [14,14,12,None] ALL select [0, 2, 3].
    for margins in ([14.0, 14.0, 12.0, 10.0], [14.0, 14.0, 12.0, 12.0], [14.0, 14.0, 12.0, None]):
        rows = [_make_history_row(i, U=u, R=r, formal=True, exploration=False) for i, (u, r) in enumerate(vals)]
        for i, row in enumerate(rows):
            row['water_subcooling_margin'] = {'C1': {'A': None, 'B': _wm_entry(margins[i])}}
        rec = {'objective_mode': 'pareto_q_dp', 'history': rows, 'fine_checks': {}, 'auto_fine_check_deferrals': {}}
        picked: list[int] = []
        for _ in range(3):
            nxt, _ = pfc._select_next_auto_candidate(rec, space, k_fine=3, objective_mode='pareto_q_dp')
            if nxt is None:
                break
            picked.append(nxt)
            rec['fine_checks'][str(nxt)] = _make_fc_entry(nxt, status='passed_formal', U=vals[nxt][0], R=vals[nxt][1])
        assert picked == [0, 2, 3], f'margins={margins}: got {picked}'

    # 2. Full on-disk run_automatic_fine_checks (continuous AND pause-after-first-point + resume).
    specs = [
        {'x': [l_val, 0.45, 0.45], 'Q_cold': u * 65000.0, 'dP_A': r * 25000.0, 'dP_B': 6000.0, 'margin_K': m}
        for l_val, (u, r), m in zip((0.80, 0.85, 0.90, 0.95), vals, (14.0, 14.0, 12.0, 10.0), strict=True)
    ]

    def _make_fake_eval(calls_log: list[int], policy: dict):
        def _fake(conds, *, output_dir, **kwargs):
            dest = Path(output_dir)
            idx = int(re.search(r'(?:coarse|design)_(\d+)', dest.name).group(1))
            s = specs[idx]
            if not dest.name.startswith('rounded_coarse_'):
                calls_log.append(idx)
            return _write_fake_batch(
                dest,
                conds,
                metrics_fn=lambda *a, s=s: {
                    'Q_hot': s['Q_cold'], 'Q_cold': s['Q_cold'], 'dP_A': s['dP_A'], 'dP_B': s['dP_B'],
                },
                formal=True,
                exploration=False,
                low_re_share=None,
                policy=policy,
                water_margins={'C1': {'A': None, 'B': _wm_entry(12.0, stage=None)}},
            )
        return _fake

    # 2a. Continuous run.
    cont_dir, cont_rec = _build_completed_water_study(tmp_path / 'h2_ties_cont', designs=specs, k_fine=3)
    policy = {
        k: cont_rec[k]
        for k in (
            'allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share',
            'allow_df_speed_admission', 'allow_calibration_transfer',
        )
    }
    cont_calls: list[int] = []
    with monkeypatch.context() as mp:
        mp.setattr(pfc, 'evaluate_compact_condition_batch', _make_fake_eval(cont_calls, policy))
        res_cont = pfc.run_automatic_fine_checks(
            cont_dir, fine_check={'enabled': True, 'k_fine': 3, 'max_extra_after_flips': 0}, workers=1,
        )
    assert cont_calls == [0, 2, 3]
    assert res_cont['recommended_indices'] == [0, 2, 3]
    assert res_cont['fine_check_summary']['auto_fine_checks_attempted'] == 3
    assert pfc.audit_fine_check_evidence(cont_dir, res_cont, strict=True)['valid'] is True

    # 2b. Pause immediately after point 0 commits, then resume to completion.
    pause_dir, pause_rec = _build_completed_water_study(tmp_path / 'h2_ties_pause', designs=specs, k_fine=3)
    phase1_calls: list[int] = []
    with monkeypatch.context() as mp:
        mp.setattr(pfc, 'evaluate_compact_condition_batch', _make_fake_eval(phase1_calls, policy))
        with pytest.raises(PausedRun):
            pfc.run_automatic_fine_checks(
                pause_dir,
                fine_check={'enabled': True, 'k_fine': 3, 'max_extra_after_flips': 0},
                workers=1,
                pause_check=lambda: len(
                    json.loads((pause_dir / 'optimization.json').read_text(encoding='utf-8')).get('fine_checks', {})
                ) >= 1,
            )
    assert phase1_calls == [0]
    mid_doc = json.loads((pause_dir / 'optimization.json').read_text(encoding='utf-8'))
    assert mid_doc['recommended_indices'] == [0]

    phase2_calls: list[int] = []
    with monkeypatch.context() as mp:
        mp.setattr(pfc, 'evaluate_compact_condition_batch', _make_fake_eval(phase2_calls, policy))
        res_resumed = pfc.run_automatic_fine_checks(
            pause_dir,
            fine_check={'enabled': True, 'k_fine': 3, 'max_extra_after_flips': 0},
            workers=1,
        )
    assert phase2_calls == [2, 3]
    assert res_resumed['recommended_indices'] == [0, 2, 3]
    assert res_resumed['fine_check_summary']['auto_fine_checks_attempted'] == 3
    assert pfc.audit_fine_check_evidence(pause_dir, res_resumed, strict=True)['valid'] is True


# ---------------------------------------------------------------------------
# 9. r3 H1 regression: shared water-margin validation across rounded coarse,
#    fine, and deferral stages (live run, locked commit, and disk audit)
# ---------------------------------------------------------------------------


def test_pr4d_r3_h1_contradictory_rounded_coarse_fine_and_deferral_audits(tmp_path, monkeypatch):
    """r3 H1 regression: reject contradictory diagnostic before deferral and in fine/deferral disk audits."""
    from functools import partial
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    from tm1.applications.optimization import multi_condition as mc

    # Build real Stage-1 scan-exhaustion diagnostic_unavailable from multi_condition.py.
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
        diag_entry = mc.extract_water_subcooling_margins(field_diag)['B']
    assert diag_entry['status'] == 'diagnostic_unavailable' and diag_entry['margin_min_lo_K'] is None

    cfg = _air_water_config(Nx=8, Ny=6, Nz=4)
    req = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}},
    }

    def _run_case(tag: str):
        root = tmp_path / f'r3_h1_{tag}'
        calls: list[tuple[int, str]] = []

        def _fake(conds, *, output_dir, **kw):
            p = Path(output_dir)
            idx = int(re.search(r'(?:coarse|design)_(\d+)', p.name).group(1))
            stage = 'raw' if p.name.startswith('design_') else 'rc' if 'coarse' in p.name else 'fine'
            calls.append((idx, stage))
            wm_b = dict(diag_entry) if (stage == 'rc' and idx == 0) else _wm_entry(18.0 - idx, stage=None)
            policy = {
                k: kw[k]
                for k in (
                    'allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share',
                    'allow_df_speed_admission', 'allow_calibration_transfer',
                )
            }
            val = _write_fake_batch(
                p,
                conds,
                metrics_fn=lambda *a, i=idx: {
                    'Q_hot': 70000.0 + 12000.0 * i,
                    'Q_cold': 70000.0 + 12000.0 * i,
                    'dP_A': 12000.0 + 6000.0 * i,
                    'dP_B': 6000.0,
                },
                formal=True,
                exploration=False,
                low_re_share=None,
                policy=policy,
                water_margins={'C1': {'A': None, 'B': wm_b}},
            )
            if tag == 'bad_lo' and stage == 'rc' and idx == 0:
                bp = p / 'batch.json'
                data = json.loads(bp.read_text(encoding='utf-8'))
                data['conditions'][0]['water_subcooling_margin']['B']['margin_min_lo_K'] = 18.0
                bp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
            return val

        with monkeypatch.context() as mp:
            mp.setattr(opt, 'evaluate_compact_condition_batch', _fake)
            mp.setattr(pfc, 'evaluate_compact_condition_batch', _fake)
            opt.run_parametric_optimization(
                [('C1', cfg, 0.877528, 12.0)],
                output_dir=root,
                variables=('L_dom_m', 'H_dom_m'),
                bounds=((0.7, 1.3), (0.35, 0.65)),
                parametric_requirements=req,
                method='sobol',
                n_init=2,
                n_iter=0,
                seed=7,
                workers=1,
                allow_low_re_corners=True,
                max_low_re_heat_share=1.0,
            )
            if tag == 'bad_lo':
                with pytest.raises(pfc.FineCheckEvidenceError, match='margin_min_lo_K=None'):
                    pfc.run_automatic_fine_checks(
                        root, fine_check={'enabled': True, 'k_fine': 3, 'max_extra_after_flips': 2}, workers=1,
                    )
                return root, calls, json.loads((root / 'optimization.json').read_text(encoding='utf-8'))
            rec = pfc.run_automatic_fine_checks(
                root, fine_check={'enabled': True, 'k_fine': 3, 'max_extra_after_flips': 2}, workers=1,
            )
            return root, calls, rec

    # A1. Valid control: design 0 defers, design 1 runs fine and becomes the sole recommendation.
    valid_root, valid_calls, valid_rec = _run_case('valid')
    assert valid_calls == [(0, 'raw'), (1, 'raw'), (0, 'rc'), (1, 'rc'), (1, 'fine')]
    assert valid_rec['recommended_indices'] == [1]
    assert list(valid_rec['auto_fine_check_deferrals']) == ['0']
    assert pfc.audit_fine_check_evidence(valid_root, valid_rec, strict=True)['valid'] is True
    assert opt.validate_completed_parametric_archive(valid_root)['status'] == 'completed'

    # A2. Contradictory diagnostic on rounded coarse rejected BEFORE deferral decision: zero fine runs, zero records.
    _bad_root, bad_calls, bad_doc = _run_case('bad_lo')
    assert bad_calls == [(0, 'raw'), (1, 'raw'), (0, 'rc')]
    assert not any(stage == 'fine' for _, stage in bad_calls)
    assert bad_doc['fine_checks'] == {}
    assert bad_doc['auto_fine_check_deferrals'] == {}

    # B. Independent disk-audit negatives on fine batch, fine-check rounded coarse, and deferral rounded coarse.
    fc1_dir = valid_root / valid_rec['fine_checks']['1']['directory']
    def0_dir = valid_root / valid_rec['auto_fine_check_deferrals']['0']['directory']
    contradictory_diag = dict(diag_entry, margin_min_lo_K=18.0)
    orig_read_text = Path.read_text

    audit_targets = [
        ('fine_contradictory', fc1_dir / 'batch.json', {'A': None, 'B': contradictory_diag}),
        ('fine_bogus', fc1_dir / 'batch.json', {'A': 42, 'B': 'bogus'}),
        ('rc_fine_contradictory', fc1_dir / 'coarse_rounded' / 'batch.json', {'A': None, 'B': contradictory_diag}),
        ('deferral_rc_contradictory', def0_dir / 'coarse_rounded' / 'batch.json', {'A': None, 'B': contradictory_diag}),
    ]
    for label, target_batch, bad_wm in audit_targets:
        assert target_batch.is_file(), f'missing target for {label}: {target_batch}'

        def _mut_read(path_self, *args, _tgt=target_batch, _wm=bad_wm, **kwargs):
            text = orig_read_text(path_self, *args, **kwargs)
            if path_self == _tgt:
                doc = json.loads(text)
                doc['conditions'][0]['water_subcooling_margin'] = deepcopy(_wm)
                return json.dumps(doc)
            return text

        with patch.object(Path, 'read_text', _mut_read):
            with pytest.raises(pfc.FineCheckEvidenceError):
                pfc.audit_fine_check_evidence(valid_root, valid_rec, strict=True)
            with pytest.raises((ValueError, pfc.FineCheckEvidenceError)):
                opt.validate_completed_parametric_archive(valid_root)


# ---------------------------------------------------------------------------
# 10. r3 M1 regression: full archive with committed fine checks (pre-4d & 4d)
#     single-field batch/summary isolation across raw, rc, passed fine, failed fine
# ---------------------------------------------------------------------------


def test_pr4d_r3_m1_full_fine_checked_pre4d_and_4d_batch_isolation(tmp_path, monkeypatch):
    """r3 M1 regression: pre-4d and 4d archives with committed fine checks enforce water_margin_mode on all batch stages."""
    from unittest.mock import patch
    from tests.python.optimization_tm1.test_parametric_fine_check import (
        test_all_checked_points_flipped_rerank_and_fallback_to_exploration,
    )

    # 1. Build a complete 4d archive with raw coarse, rounded coarse, passed fine (#3), and failed fine (#1).
    work_4d = tmp_path / 'm1_full_4d'
    work_4d.mkdir()
    with monkeypatch.context() as mp:
        test_all_checked_points_flipped_rerank_and_fallback_to_exploration(work_4d, mp)
    dir_4d = work_4d / 'flip_out'
    rec_4d = json.loads((dir_4d / 'optimization.json').read_text(encoding='utf-8'))
    assert rec_4d['fine_checks']['1']['point_verification_status'] != 'passed_formal'
    assert rec_4d['fine_checks']['3']['point_verification_status'] in ('passed_formal', 'passed_exploration')

    # 2. Construct an exact pre-4d (63e40079 schema) clone with committed fine checks and recomputed record SHA-256s.
    dir_pre = tmp_path / 'm1_full_pre4d'
    shutil.copytree(dir_4d, dir_pre)
    inp_pre_p = dir_pre / 'optimization-input.json'
    opt_pre_p = dir_pre / 'optimization.json'
    inp_pre = json.loads(inp_pre_p.read_text(encoding='utf-8'))
    opt_pre = json.loads(opt_pre_p.read_text(encoding='utf-8'))
    for doc in (inp_pre, opt_pre):
        doc.pop('layer1_prescreen_policy', None)
        doc.pop('failure_model', None)
        doc.pop('failure_model_summary', None)
    opt_pre.pop('auto_fine_check_deferrals', None)
    if isinstance(inp_pre.get('fine_check'), dict):
        inp_pre['fine_check'].pop('fine_dp_metric_tol', None)
    if isinstance(opt_pre.get('fine_check_config'), dict):
        opt_pre['fine_check_config'].pop('fine_dp_metric_tol', None)
    for row in opt_pre.get('history') or ():
        row.pop('water_subcooling_margin', None)
    fcs_pre = opt_pre.get('fine_check_summary')
    if isinstance(fcs_pre, dict):
        fcs_pre.pop('auto_fine_checks_attempted', None)
        fcs_pre.pop('auto_deferrals_count', None)
        fcs_pre.pop('auto_deferred_indices', None)
    ps_pre = opt_pre.get('analytic_prescreen')
    if isinstance(ps_pre, dict):
        ps_pre.pop('rejection_counts', None)
        if isinstance(ps_pre.get('initial'), dict):
            ps_pre['initial'].pop('rejection_counts', None)
        for it in ps_pre.get('iterations') or ():
            it.pop('rejection_counts', None)
            for rd in it.get('rounds') or ():
                rd.pop('rejection_counts', None)
    _post4d_comp_keys = ('dp_tolerance_rel', 'metric_tolerances_rel', 'limiting_rel_diff')
    for fc_entry in (opt_pre.get('fine_checks') or {}).values():
        fc_entry.pop('water_subcooling_margin', None)
        fc_entry.pop('fine_dp_metric_tol', None)
        for ck in ('comparison', 'diagnostic_comparison'):
            if isinstance(fc_entry.get(ck), dict):
                for pk in _post4d_comp_keys:
                    fc_entry[ck].pop(pk, None)
        fc_json_p = dir_pre / fc_entry['record_file']
        fc_doc = json.loads(fc_json_p.read_text(encoding='utf-8'))
        fc_doc.pop('water_subcooling_margin', None)
        fc_doc.pop('fine_dp_metric_tol', None)
        for ck in ('comparison', 'diagnostic_comparison'):
            if isinstance(fc_doc.get(ck), dict):
                for pk in _post4d_comp_keys:
                    fc_doc[ck].pop(pk, None)
        fc_json_p.write_text(json.dumps(fc_doc, indent=2) + '\n', encoding='utf-8')
        fc_entry['record_sha256'] = pfc._sha256_file(fc_json_p)
    for bp in sorted(dir_pre.rglob('batch.json')):
        bdoc = json.loads(bp.read_text(encoding='utf-8'))
        for crow in bdoc.get('conditions') or ():
            if isinstance(crow, dict):
                crow.pop('water_subcooling_margin', None)
        bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
    inp_pre_p.write_text(json.dumps(inp_pre, indent=2) + '\n', encoding='utf-8')
    opt_pre_p.write_text(json.dumps(opt_pre, indent=2) + '\n', encoding='utf-8')

    # Positive controls: clean pre-4d (allow_pre_4d_archive=True) and clean 4d (allow_pre_4d_archive=False) both pass!
    assert opt.validate_completed_parametric_archive(dir_pre, allow_pre_4d_archive=True)['status'] == 'completed'
    assert pfc.audit_fine_check_evidence(dir_pre, opt_pre, strict=True, allow_pre_4d_archive=True)['valid'] is True
    assert opt.validate_completed_parametric_archive(dir_4d, allow_pre_4d_archive=False)['status'] == 'completed'
    assert pfc.audit_fine_check_evidence(dir_4d, rec_4d, strict=True, allow_pre_4d_archive=False)['valid'] is True

    orig_read_text = Path.read_text

    # Pre-4d single-field negatives: raw, rc, passed fine, failed fine, summary.
    pre_dir0 = dir_pre / opt_pre['fine_checks']['0']['directory']
    pre_dir1 = dir_pre / opt_pre['fine_checks']['1']['directory']
    pre_dir3 = dir_pre / opt_pre['fine_checks']['3']['directory']
    for label, target in (
        ('raw', dir_pre / 'design_0000' / 'batch.json'),
        ('rc', pre_dir0 / 'coarse_rounded' / 'batch.json'),
        ('fine', pre_dir3 / 'batch.json'),
        ('failed_fine', pre_dir1 / 'batch.json'),
        ('summary', opt_pre_p),
    ):
        assert target.is_file(), f'missing pre-4d target {label}: {target}'

        def _mut_pre(path_self, *args, _lbl=label, _tgt=target, **kwargs):
            text = orig_read_text(path_self, *args, **kwargs)
            if path_self == _tgt:
                doc = json.loads(text)
                if _lbl == 'summary':
                    doc['fine_check_summary']['auto_fine_checks_attempted'] = 4
                else:
                    doc['conditions'][0]['water_subcooling_margin'] = {'A': None, 'B': None}
                return json.dumps(doc)
            return text

        with patch.object(Path, 'read_text', _mut_pre):
            with pytest.raises((ValueError, pfc.FineCheckEvidenceError)):
                opt.validate_completed_parametric_archive(dir_pre, allow_pre_4d_archive=True)
            with pytest.raises(pfc.FineCheckEvidenceError):
                pfc.audit_fine_check_evidence(
                    dir_pre,
                    json.loads(opt_pre_p.read_text(encoding='utf-8')),
                    strict=True,
                    allow_pre_4d_archive=True,
                )

    # PR 4d single-field negatives: missing water_subcooling_margin on raw/rc/fine/failed_fine, plus {'A': 42, 'B': 'bogus'}.
    d4_dir0 = dir_4d / rec_4d['fine_checks']['0']['directory']
    d4_dir1 = dir_4d / rec_4d['fine_checks']['1']['directory']
    d4_dir3 = dir_4d / rec_4d['fine_checks']['3']['directory']
    for label, target in (
        ('raw_missing', dir_4d / 'design_0000' / 'batch.json'),
        ('rc_missing', d4_dir0 / 'coarse_rounded' / 'batch.json'),
        ('fine_missing', d4_dir3 / 'batch.json'),
        ('failed_fine_missing', d4_dir1 / 'batch.json'),
        ('fine_bogus', d4_dir3 / 'batch.json'),
    ):
        assert target.is_file(), f'missing 4d target {label}: {target}'

        def _mut_4d(path_self, *args, _lbl=label, _tgt=target, **kwargs):
            text = orig_read_text(path_self, *args, **kwargs)
            if path_self == _tgt:
                doc = json.loads(text)
                if _lbl == 'fine_bogus':
                    doc['conditions'][0]['water_subcooling_margin'] = {'A': 42, 'B': 'bogus'}
                else:
                    doc['conditions'][0].pop('water_subcooling_margin')
                return json.dumps(doc)
            return text

        with patch.object(Path, 'read_text', _mut_4d):
            with pytest.raises((ValueError, pfc.FineCheckEvidenceError)):
                opt.validate_completed_parametric_archive(dir_4d, allow_pre_4d_archive=False)
            with pytest.raises(pfc.FineCheckEvidenceError):
                pfc.audit_fine_check_evidence(
                    dir_4d,
                    json.loads((dir_4d / 'optimization.json').read_text(encoding='utf-8')),
                    strict=True,
                    allow_pre_4d_archive=False,
                )


def _wm_custom(margin_lo: float, tmax_K: float, *, stage: str | None = 'raw_coarse') -> dict:
    d = _wm_entry(margin_lo, stage=stage)
    d['tmax_K'] = float(tmax_K)
    return d


def test_followup_item2_online_water_bias_tier_demotion_and_deferral_audit(tmp_path, monkeypatch):
    """Item 2: online coarse-to-fine water bias updates Tier 1/2 around 363.15 K and binds deferral audit."""
    cfg = _air_water_config(Nx=8, Ny=6, Nz=4)
    space = build_parametric_space(
        [('C1', cfg, 0.877528, 12.0)],
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.75, 1.25), (0.40, 0.60), (0.40, 0.60)),
        port_template='full_open',
        arrangement='cross',
        allow_low_re_corners=True,
        max_low_re_heat_share=1.0,
    )

    # 1. G4-G3 replay: after Check 1 (#0 ~ #31) observes dTmax = +14.24 K, #1 (~ #22, Tmax=351.23 K) is demoted
    #    out of Tier 1 while #2/#3 (~ #11/#2, Tmax=341.6..341.9 K) stay Tier 1.
    def _row(idx, u, r, m_k, tmax_k):
        row = _make_history_row(idx, U=u, R=r, formal=True, exploration=False)
        row['water_subcooling_margin'] = {'C1': {'A': None, 'B': _wm_custom(m_k, tmax_k, stage='raw_coarse')}}
        return row

    g3_rows = [
        _row(0, 1.176447, 0.3045, 24.55, 347.49),  # lowest R (#31)
        _row(1, 1.176451, 0.3465, 20.58, 351.23),  # near-limit (#22)
        _row(2, 1.176456, 0.3936, 30.09, 341.57),  # safe knee (#11)
        _row(3, 1.176467, 0.5444, 29.07, 341.87),  # safe highest U (#2)
    ]
    fc_check1 = {
        '0': {
            'point_verification_status': 'passed_formal',
            'trigger': 'automatic',
            'water_subcooling_margin': {
                'raw_coarse': {'C1': {'A': None, 'B': _wm_custom(24.55, 347.49, stage='raw_coarse')}},
                'rounded_coarse': {'C1': {'A': None, 'B': _wm_custom(24.79, 347.32, stage='rounded_coarse')}},
                'fine': {'C1': {'A': None, 'B': _wm_custom(10.56, 361.56, stage='fine')}},
            },
        },
    }
    b_sub, b_prop, srcs = pfc._effective_water_tier_thresholds(fc_check1, [('C1', 'B')])
    assert b_sub == pytest.approx(15.0, abs=1e-12)
    assert b_prop == pytest.approx(14.24, abs=1e-12)
    assert srcs == [0]
    rec_g3 = {'objective_mode': 'pareto_q_dp', 'history': g3_rows, 'fine_checks': fc_check1, 'auto_fine_check_deferrals': {}}
    nxt, _ = pfc._select_next_auto_candidate(rec_g3, space, k_fine=3, objective_mode='pareto_q_dp', enforce_water_prop_ceiling=True)
    assert nxt == 2
    rec_g3_step2 = {**rec_g3, 'fine_checks': {**fc_check1, '2': {'point_verification_status': 'passed_formal'}}}
    nxt2, _ = pfc._select_next_auto_candidate(rec_g3_step2, space, k_fine=3, objective_mode='pareto_q_dp', enforce_water_prop_ceiling=True)
    assert nxt2 == 3
    # Mark #3 and #2 as passed: #1 (351.23 K > 363.15 - 14.24) is never promoted into Tier 1.
    fc_g3_done = {**fc_check1, '2': {'point_verification_status': 'passed_formal'}, '3': {'point_verification_status': 'passed_formal'}}
    rec_g3_done = {**rec_g3, 'fine_checks': fc_g3_done}
    assert pfc._select_next_auto_candidate(rec_g3_done, space, k_fine=3, objective_mode='pareto_q_dp', enforce_water_prop_ceiling=True) == (None, False)

    # 2. G4-G2 replay: after Check 1 (#0 ~ #18) flips with dTmax = +14.72 K, all remaining points enter Tier 2
    #    ordered by headroom descending (#2: 349.03 -> #1: 349.17 -> #3: 351.71), skipping #4 (354.51 K).
    g2_rows = [
        _row(0, 1.176446, 0.2801, 22.69, 349.45),  # #18 (flipped)
        _row(1, 1.176481, 0.3035, 22.80, 349.17),  # #33
        _row(2, 1.176482, 0.3155, 22.88, 349.03),  # #31
        _row(3, 1.176486, 0.3783, 20.05, 351.71),  # #24
        _row(4, 1.176490, 0.4574, 16.79, 354.51),  # #30 (must be skipped)
    ]
    fc_g2_flip = {
        '0': {
            'point_verification_status': 'flipped',
            'trigger': 'automatic',
            'water_subcooling_margin': {
                'raw_coarse': {'C1': {'A': None, 'B': _wm_custom(22.69, 349.45, stage='raw_coarse')}},
                'rounded_coarse': {'C1': {'A': None, 'B': _wm_custom(22.70, 349.43, stage='rounded_coarse')}},
                'fine': {'C1': {'A': None, 'B': _wm_custom(7.99, 364.15, stage='fine')}},
            },
        },
    }
    fc_g2 = dict(fc_g2_flip)
    picked_g2 = []
    for _ in range(3):
        rec_g2 = {'objective_mode': 'pareto_q_dp', 'history': g2_rows, 'fine_checks': fc_g2, 'auto_fine_check_deferrals': {}}
        cand, _ = pfc._select_next_auto_candidate(rec_g2, space, k_fine=3, objective_mode='pareto_q_dp', enforce_water_prop_ceiling=True)
        assert cand is not None
        picked_g2.append(cand)
        fc_g2[str(cand)] = {'point_verification_status': 'passed_formal', 'trigger': 'automatic'}
    assert picked_g2 == [2, 1, 3]
    assert 4 not in picked_g2

    # 3. High-pressure water (T_sat=425 K, m=65 K, Tmax=360 K): demoted under strict extrap, Tier 1 under allow_extrap.
    hp_rows = [
        _row(0, 1.10, 0.25, 65.0, 360.0),  # 363.15 - 360 = 3.15 < 6.0 K -> Tier 2 if strict
        _row(1, 1.15, 0.45, 75.0, 350.0),  # 363.15 - 350 = 13.15 >= 6.0 K -> Tier 1
    ]
    rec_hp = {'objective_mode': 'pareto_q_dp', 'history': hp_rows, 'fine_checks': {}, 'auto_fine_check_deferrals': {}}
    assert pfc._select_next_auto_candidate(rec_hp, space, k_fine=1, objective_mode='pareto_q_dp', enforce_water_prop_ceiling=True)[0] == 1
    assert pfc._select_next_auto_candidate(rec_hp, space, k_fine=1, objective_mode='pareto_q_dp', enforce_water_prop_ceiling=False)[0] == 0

    # 4. Non-regression on F-1 small bias (dTmax=3.75 K < 6.0 K floor): floors stay at (15.0, 6.0 K).
    fc_f1 = {'0': {'water_subcooling_margin': {
        'rounded_coarse': {'C1': {'A': None, 'B': _wm_custom(37.96, 334.96, stage='rounded_coarse')}},
        'fine': {'C1': {'A': None, 'B': _wm_custom(34.21, 338.71, stage='fine')}},
    }}}
    assert pfc._effective_water_tier_thresholds(fc_f1, [('C1', 'B')]) == (15.0, 6.0, [0])

    # 5. End-to-end deferral triggered by updated online bias + strict tamper audit.
    study_dir = tmp_path / 'item2_bias_deferral'
    designs = [
        {'x': [1.0004, 0.5004, 0.5004], 'Q_cold': 66000.0, 'dP_A': 10000.0, 'dP_B': 2000.0, 'margin_K': 25.0},  # #0 lowest R -> Check 1 (measures +14.5 K)
        {'x': [1.1004, 0.5004, 0.5004], 'Q_cold': 75000.0, 'dP_A': 14000.0, 'dP_B': 2000.0, 'margin_K': 24.5},  # #1 highest U -> rc crosses updated bias -> deferred!
        {'x': [1.0504, 0.5004, 0.5004], 'Q_cold': 71000.0, 'dP_A': 11500.0, 'dP_B': 2000.0, 'margin_K': 32.0},  # #2 knee -> safe Tier 1
        {'x': [1.0704, 0.5004, 0.5004], 'Q_cold': 73000.0, 'dP_A': 12500.0, 'dP_B': 2000.0, 'margin_K': 31.0},  # #3 extra Tier 1
    ]
    _build_completed_water_study(study_dir, designs=designs, k_fine=3, max_extra_after_flips=2, formal=True)
    # Fix raw coarse Tmax for #0 (347.5), #1 (348.2 -> rc 349.5 crosses 363.15-14.5=348.65), #2 (340.5), #3 (341.5).
    rec_init = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
    for idx_i, (m_i, t_i) in enumerate(((25.0, 347.5), (24.5, 348.2), (32.0, 340.5), (31.0, 341.5))):
        rec_init['history'][idx_i]['water_subcooling_margin']['C1']['B'] = _wm_custom(m_i, t_i, stage='raw_coarse')
        bp = study_dir / f'design_{idx_i:04d}' / 'batch.json'
        bdoc = json.loads(bp.read_text(encoding='utf-8'))
        bdoc['conditions'][0]['water_subcooling_margin']['B'] = _wm_custom(m_i, t_i, stage=None)
        bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
    (study_dir / 'optimization.json').write_text(json.dumps(rec_init, indent=2) + '\n', encoding='utf-8')

    def _mock_water_batch(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = out_p.name.startswith('.staging_coarse_')
        m_idx = re.search(r'(?:design|coarse)_(\d{4})_', out_p.name)
        idx = int(m_idx.group(1))
        d = designs[idx]
        if idx == 0:
            wm = {'A': None, 'B': _wm_custom(25.0 if is_rc else 10.5, 347.5 if is_rc else 362.0, stage=None)}
        elif idx == 1:
            # Raw Tmax=348.2 <= 348.65 (Tier 1 under 14.5 K bias), rc Tmax=349.5 > 348.65 -> deferred!
            wm = {'A': None, 'B': _wm_custom(23.2, 349.5, stage=None)}
        else:
            wm = {'A': None, 'B': _wm_custom(31.0 if is_rc else 20.0, 341.5 if is_rc else 352.5, stage=None)}
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': d['Q_cold'], 'Q_cold': d['Q_cold'], 'dP_A': d['dP_A'], 'dP_B': d['dP_B']},
            formal=True, exploration=False, water_margins={'C1': wm},
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _mock_water_batch)
    monkeypatch.setattr(pfc, 'load_result', lambda path: None)
    rep = pfc.run_automatic_fine_checks(
        study_dir, fine_check={'enabled': True, 'k_fine': 3, 'max_extra_after_flips': 2}, workers=1,
    )
    assert '0' in rep['fine_checks'] and '2' in rep['fine_checks']
    assert list(rep['auto_fine_check_deferrals']) == ['1']
    def1 = rep['auto_fine_check_deferrals']['1']
    assert def1['bias_source_indices'] == [0]
    assert def1['water_prop_upper_K'] == pytest.approx(363.15, abs=1e-12)
    assert def1['water_tmax_bias_K'] == pytest.approx(14.5, abs=1e-12)
    assert pfc.audit_fine_check_evidence(study_dir, rep, strict=True)['valid'] is True

    # Strict deferral tamper tests: wrong bias, omitted prior auto source, or nonexistent source MUST fail audit.
    def1_rel = def1['record_file']
    orig_def1 = json.loads((study_dir / def1_rel).read_text(encoding='utf-8'))
    for tag, mut_doc in (
        ('bad_bias', {**orig_def1, 'water_tmax_bias_K': 6.0}),
        ('omit_src', {**orig_def1, 'bias_source_indices': [], 'water_tmax_bias_K': 6.0}),
        ('missing_src', {**orig_def1, 'bias_source_indices': [0, 99]}),
    ):
        tdir = tmp_path / f'tamper_def_{tag}'
        shutil.copytree(study_dir, tdir)
        dp = tdir / def1_rel
        dp.write_text(json.dumps(mut_doc, indent=2) + '\n', encoding='utf-8')
        trec = json.loads((tdir / 'optimization.json').read_text(encoding='utf-8'))
        trec['auto_fine_check_deferrals']['1']['record_sha256'] = pfc._sha256_file(dp)
        trec['auto_fine_check_deferrals']['1']['water_tmax_bias_K'] = mut_doc['water_tmax_bias_K']
        trec['auto_fine_check_deferrals']['1']['bias_source_indices'] = mut_doc['bias_source_indices']
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.audit_fine_check_evidence(tdir, trec, strict=True)


def test_followup_r2_m1_deferral_audit_all_triggers_and_exact_thresholds(tmp_path, monkeypatch):
    """r2 M1: deferral audit recomputes full ordered sources across both triggers and compares thresholds exactly."""
    import math

    def _wm_custom(margin_K: float, tmax_K: float, *, stage: str | None = 'raw_coarse'):
        d = {
            'status': 'available',
            'margin_min_lo_K': float(margin_K),
            'margin_min_hi_K': float(margin_K) + 0.01,
            'bracket_width_K': 0.01,
            'tmax_K': float(tmax_K),
            'p_at_min_Pa': 97760.0,
            't_at_min_K': float(tmax_K),
            'tsat_lo_at_min_K': float(tmax_K) + float(margin_K),
            'tsat_hi_at_min_K': float(tmax_K) + float(margin_K) + 0.01,
            'cell_index': 0,
            'pressure_source': 'field',
        }
        if stage is not None:
            d['stage'] = stage
        return d

    study_dir = tmp_path / 'm1_ondemand_deferral'
    designs = [
        {'x': [1.0004, 0.5004, 0.5004], 'Q_cold': 66000.0, 'dP_A': 10000.0, 'dP_B': 2000.0, 'margin_K': 25.0},
        {'x': [1.1004, 0.5004, 0.5004], 'Q_cold': 75000.0, 'dP_A': 14000.0, 'dP_B': 2000.0, 'margin_K': 24.5},
        {'x': [1.0504, 0.5004, 0.5004], 'Q_cold': 71000.0, 'dP_A': 11500.0, 'dP_B': 2000.0, 'margin_K': 32.0},
        {'x': [1.0704, 0.5004, 0.5004], 'Q_cold': 73000.0, 'dP_A': 12500.0, 'dP_B': 2000.0, 'margin_K': 31.0},
    ]
    _build_completed_water_study(study_dir, designs=designs, k_fine=3, max_extra_after_flips=2, formal=True)
    rec_init = json.loads((study_dir / 'optimization.json').read_text(encoding='utf-8'))
    for idx_i, (m_i, t_i) in enumerate(((25.0, 347.5), (24.5, 348.2), (32.0, 340.5), (31.0, 341.5))):
        rec_init['history'][idx_i]['water_subcooling_margin']['C1']['B'] = _wm_custom(m_i, t_i, stage='raw_coarse')
        bp = study_dir / f'design_{idx_i:04d}' / 'batch.json'
        bdoc = json.loads(bp.read_text(encoding='utf-8'))
        bdoc['conditions'][0]['water_subcooling_margin']['B'] = _wm_custom(m_i, t_i, stage=None)
        bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
    (study_dir / 'optimization.json').write_text(json.dumps(rec_init, indent=2) + '\n', encoding='utf-8')

    def _mock_water_batch(conditions, *, output_dir, **kwargs):
        out_p = Path(output_dir)
        is_rc = out_p.name.startswith('.staging_coarse_')
        idx = int(re.search(r'(?:design|coarse)_(\d{4})_', out_p.name).group(1))
        d = designs[idx]
        if idx == 0:
            wm = {'A': None, 'B': _wm_custom(25.0 if is_rc else 10.5, 347.5 if is_rc else 362.0, stage=None)}
        elif idx == 1:
            # 14.2 K / 358.5 K triggers deferral under BOTH 6.0 K floor and 14.5 K updated bias.
            wm = {'A': None, 'B': _wm_custom(14.2, 358.5, stage=None)}
        else:
            wm = {'A': None, 'B': _wm_custom(31.0 if is_rc else 12.0, 341.5 if is_rc else 359.5, stage=None)}
        return _write_fake_batch(
            out_p, conditions,
            metrics_fn=lambda cid, c, ma, mb: {'Q_hot': d['Q_cold'], 'Q_cold': d['Q_cold'], 'dP_A': d['dP_A'], 'dP_B': d['dP_B']},
            formal=True, exploration=False, water_margins={'C1': wm},
            policy={k: kwargs[k] for k in ('allow_nu_re_extrapolation', 'allow_low_re_corners', 'max_low_re_heat_share', 'allow_df_speed_admission', 'allow_calibration_transfer')},
        )

    monkeypatch.setattr(pfc, 'evaluate_compact_condition_batch', _mock_water_batch)
    monkeypatch.setattr(pfc, 'load_result', lambda path: None)

    # 1. Commit #0 on-demand (rev 1, +14.5 K bias), then run automatic (defers #1 at rev 2, passes #2 at rev 3 with +18 K).
    rep_od = pfc.verify_parametric_design(study_dir, 0, workers=1)
    assert rep_od['fine_checks']['0']['trigger'] == 'on_demand'
    assert rep_od['fine_checks']['0']['published_revision'] == 1
    rep = pfc.run_automatic_fine_checks(
        study_dir, fine_check={'enabled': True, 'k_fine': 3, 'max_extra_after_flips': 2}, workers=1,
    )
    def1 = rep['auto_fine_check_deferrals']['1']
    assert def1['published_revision'] == 2
    assert def1['bias_source_indices'] == [0]
    assert def1['water_tmax_bias_K'] == 14.5
    assert rep['fine_checks']['2']['published_revision'] > def1['published_revision']

    # Later-record positive control: later paired check #2 (+18 K at rev > 2) does not invalidate rev-2 deferral #1.
    assert pfc.audit_fine_check_evidence(study_dir, rep, strict=True)['valid'] is True

    def1_rel = def1['record_file']
    orig_def1 = json.loads((study_dir / def1_rel).read_text(encoding='utf-8'))

    # Negative counterexamples: omit prior on-demand source #0, 1-ULP threshold drift, or include later rev #2.
    for tag, mut_doc in (
        ('omit_ondemand_src', {**orig_def1, 'bias_source_indices': [], 'water_tmax_bias_K': 6.0}),
        ('ulp_bias', {**orig_def1, 'water_tmax_bias_K': math.nextafter(14.5, math.inf)}),
        ('later_src', {**orig_def1, 'bias_source_indices': [0, 2], 'water_tmax_bias_K': 18.0}),
    ):
        tdir = tmp_path / f'm1_tamper_{tag}'
        shutil.copytree(study_dir, tdir)
        dp = tdir / def1_rel
        dp.write_text(json.dumps(mut_doc, indent=2) + '\n', encoding='utf-8')
        trec = json.loads((tdir / 'optimization.json').read_text(encoding='utf-8'))
        trec['auto_fine_check_deferrals']['1']['record_sha256'] = pfc._sha256_file(dp)
        trec['auto_fine_check_deferrals']['1']['bias_source_indices'] = mut_doc['bias_source_indices']
        trec['auto_fine_check_deferrals']['1']['water_tmax_bias_K'] = mut_doc['water_tmax_bias_K']
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.audit_fine_check_evidence(tdir, trec, strict=True)


def test_followup_r2_m2_readonly_pre4d_comparison_and_limiting_metric(tmp_path, monkeypatch):
    """r2 M2: read-only pre-4d audit accepts baseline comparison/diagnostic_comparison shape and preserves limiting_metric."""
    from tests.python.optimization_tm1.test_parametric_fine_check import (
        test_all_checked_points_flipped_rerank_and_fallback_to_exploration,
    )
    from tm1.data_types.metric_spec import full_metric_version
    from tm1.postprocess import verification_policy as vp

    # 1. Verify dp_rel_tol == rel_tol reproduces exact baseline raw-maximum limiting_metric ordering.
    bo_specs = {
        'Q_hot_W': ('W', full_metric_version('Q_A')),
        'Q_cold_uptake_W': ('W', full_metric_version('Q_B')),
        'dP_hot_Pa': ('Pa', full_metric_version('dP_A')),
        'dP_cold_Pa': ('Pa', full_metric_version('dP_B')),
        'T_out_hot_K': ('K', full_metric_version('T_out_A')),
        'T_out_cold_K': ('K', full_metric_version('T_out_B')),
    }
    coarse_eq = [{'case': 1, 'status': 'completed', 'metrics': {
        'Q_hot_W': 1005.0, 'Q_cold_uptake_W': 1005.0, 'dP_hot_Pa': 5040.0, 'dP_cold_Pa': 2016.0,
        'T_out_hot_K': 330.0, 'T_out_cold_K': 380.0,
    }, 'metric_specs': bo_specs}]
    fine_eq = [{'case': 1, 'status': 'completed', 'metrics': {
        'Q_hot_W': 1000.0, 'Q_cold_uptake_W': 1000.0, 'dP_hot_Pa': 5000.0, 'dP_cold_Pa': 2000.0,
        'T_out_hot_K': 330.0, 'T_out_cold_K': 380.0,
    }, 'metric_specs': bo_specs}]
    cmp_pre = vp.compare_coarse_fine_metrics(coarse_eq, fine_eq, rel_tol=0.01, dp_rel_tol=0.01, mode='bo')
    # dP_hot_Pa and dP_cold_Pa tie at 0.8% > Q 0.5%; baseline `rel >= max_rel_diff` selects later metric dP_cold_Pa.
    assert cmp_pre['limiting_metric'] == 'dP_cold_Pa'
    assert cmp_pre['max_rel_diff'] == cmp_pre['limiting_rel_diff']

    # 2. Construct true baseline-shape pre-4d archive (with both comparison and diagnostic_comparison).
    work_4d = tmp_path / 'm2_4d'
    work_4d.mkdir()
    with monkeypatch.context() as mp:
        test_all_checked_points_flipped_rerank_and_fallback_to_exploration(work_4d, mp)
    dir_pre = tmp_path / 'm2_baseline_pre4d'
    shutil.copytree(work_4d / 'flip_out', dir_pre)
    inp_p, opt_p = dir_pre / 'optimization-input.json', dir_pre / 'optimization.json'
    inp_pre = json.loads(inp_p.read_text(encoding='utf-8'))
    opt_pre = json.loads(opt_p.read_text(encoding='utf-8'))
    for doc in (inp_pre, opt_pre):
        for k in ('layer1_prescreen_policy', 'failure_model', 'failure_model_summary'):
            doc.pop(k, None)
    opt_pre.pop('auto_fine_check_deferrals', None)
    if isinstance(inp_pre.get('fine_check'), dict):
        inp_pre['fine_check'].pop('fine_dp_metric_tol', None)
    if isinstance(opt_pre.get('fine_check_config'), dict):
        opt_pre['fine_check_config'].pop('fine_dp_metric_tol', None)
    for row in opt_pre.get('history') or ():
        row.pop('water_subcooling_margin', None)
    if isinstance(opt_pre.get('fine_check_summary'), dict):
        for k in ('auto_fine_checks_attempted', 'auto_deferrals_count', 'auto_deferred_indices'):
            opt_pre['fine_check_summary'].pop(k, None)
    if isinstance(opt_pre.get('analytic_prescreen'), dict):
        ps = opt_pre['analytic_prescreen']
        ps.pop('rejection_counts', None)
        if isinstance(ps.get('initial'), dict):
            ps['initial'].pop('rejection_counts', None)
        for it in ps.get('iterations') or ():
            it.pop('rejection_counts', None)
            for rd in it.get('rounds') or ():
                rd.pop('rejection_counts', None)
    _post4d_keys = ('dp_tolerance_rel', 'metric_tolerances_rel', 'limiting_rel_diff')
    saw_diag = False
    for fc_ent in (opt_pre.get('fine_checks') or {}).values():
        fc_ent.pop('water_subcooling_margin', None)
        fc_ent.pop('fine_dp_metric_tol', None)
        fcp = dir_pre / fc_ent['record_file']
        fc_doc = json.loads(fcp.read_text(encoding='utf-8'))
        fc_doc.pop('water_subcooling_margin', None)
        fc_doc.pop('fine_dp_metric_tol', None)
        for ck in ('comparison', 'diagnostic_comparison'):
            if isinstance(fc_doc.get(ck), dict):
                if ck == 'diagnostic_comparison':
                    saw_diag = True
                for pk in _post4d_keys:
                    fc_doc[ck].pop(pk, None)
                    fc_ent[ck].pop(pk, None)
        fcp.write_text(json.dumps(fc_doc, indent=2) + '\n', encoding='utf-8')
        fc_ent['record_sha256'] = pfc._sha256_file(fcp)
    assert saw_diag is True
    for bp in sorted(dir_pre.rglob('batch.json')):
        bdoc = json.loads(bp.read_text(encoding='utf-8'))
        for crow in bdoc.get('conditions') or ():
            if isinstance(crow, dict):
                crow.pop('water_subcooling_margin', None)
        bp.write_text(json.dumps(bdoc, indent=2) + '\n', encoding='utf-8')
    inp_p.write_text(json.dumps(inp_pre, indent=2) + '\n', encoding='utf-8')
    opt_p.write_text(json.dumps(opt_pre, indent=2) + '\n', encoding='utf-8')

    # Positive: baseline pre-4d archive passes explicit read-only audit and completed-archive read.
    assert pfc.audit_fine_check_evidence(dir_pre, opt_pre, strict=True, allow_pre_4d_archive=True)['valid'] is True
    assert opt.validate_completed_parametric_archive(dir_pre, allow_pre_4d_archive=True)['recommended_indices'] == [3]

    # Negative 1: current-format read, resume, and repeat MUST reject baseline pre-4d archive.
    with pytest.raises(pfc.FineCheckEvidenceError):
        pfc.audit_fine_check_evidence(dir_pre, opt_pre, strict=True, allow_pre_4d_archive=False)
    with pytest.raises(ValueError):
        opt.validate_completed_parametric_archive(dir_pre, allow_pre_4d_archive=False)
    with pytest.raises(ValueError):
        opt.resume_parametric_optimization(opt_p, output_dir=tmp_path / 'm2_resume_out')
    with pytest.raises(ValueError):
        opt.repeat_parametric_optimization(inp_p, output_dir=tmp_path / 'm2_repeat_out', on_output_created=None)

    # Negative 2: pre-4d read-only audit rejects mixed post-4d keys or tampered comparison values.
    for tag, inject_key in (('mixed_dp_key', 'dp_tolerance_rel'), ('bad_max_diff', 'max_rel_diff')):
        tdir = tmp_path / f'm2_bad_{tag}'
        shutil.copytree(dir_pre, tdir)
        trec = json.loads((tdir / 'optimization.json').read_text(encoding='utf-8'))
        fc3_ent = trec['fine_checks']['3']
        fc3_p = tdir / fc3_ent['record_file']
        fc3_doc = json.loads(fc3_p.read_text(encoding='utf-8'))
        fc3_doc['comparison'][inject_key] = 0.02 if inject_key == 'dp_tolerance_rel' else 0.99
        fc3_ent['comparison'][inject_key] = fc3_doc['comparison'][inject_key]
        fc3_p.write_text(json.dumps(fc3_doc, indent=2) + '\n', encoding='utf-8')
        fc3_ent['record_sha256'] = pfc._sha256_file(fc3_p)
        (tdir / 'optimization.json').write_text(json.dumps(trec, indent=2) + '\n', encoding='utf-8')
        with pytest.raises(pfc.FineCheckEvidenceError):
            pfc.audit_fine_check_evidence(tdir, trec, strict=True, allow_pre_4d_archive=True)

    # L1 doc key hygiene check: numerical-contracts EN/ZH must use tmax_K, not T_max_K.
    repo_root = Path(__file__).resolve().parents[3]
    for rel in ('docs/numerical-contracts.md', 'docs/numerical-contracts.zh-CN.md'):
        assert 'T_max_K' not in (repo_root / rel).read_text(encoding='utf-8')
