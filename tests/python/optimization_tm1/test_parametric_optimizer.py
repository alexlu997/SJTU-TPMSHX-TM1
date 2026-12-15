"""Unit, negative, pass-through, and small-grid regression tests for optimization_parametric_v1."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from tm1.applications.optimization import optimization_job as job_mod
from tm1.applications.optimization import parametric_optimizer as opt
from tm1.applications.optimization.parametric_objectives import validate_parametric_requirements
from tm1.applications.optimization.parametric_space import build_parametric_space
from tm1.applications.protocol.catalog import Catalog
from tm1.applications.protocol.framing import ProtocolError
from tm1.data_types.compute_config import ComputeConfig, FluidConfig, GeometryConfig, SolverConfig
from tm1.data_types.metric_spec import MetricSpec, full_metric_version
from tm1.data_types.performance_result import MetricValue, PerformanceResult
from tm1.run_control.module_ports import RunControl
from tm1.run_control.paused_run import PausedRun
from tests.python.optimization_tm1.test_multi_condition_batch import native_control as native_control


def _air_3d_config(
    *,
    L_dom_m: float = 1.0,
    H_dom_m: float = 0.5,
    Lz_m: float = 0.5,
    L_cell_mm: float = 7.0,
    t_wall_mm: float = 0.6,
    Nx: int = 8,
    Ny: int = 6,
    Nz: int = 4,
    df_mode: str = 'cfd_smooth',
    T_in_A_K: float = 422.0,
    T_in_B_K: float = 322.0,
    P_in_A_Pa: float = 192362.0,
    P_in_B_Pa: float = 101325.0,
) -> ComputeConfig:
    base = ComputeConfig()
    return ComputeConfig(
        geometry=GeometryConfig(
            tpms='Gyroid',
            L_dom_m=L_dom_m,
            H_dom_m=H_dom_m,
            Lz_m=Lz_m,
            L_cell_mm=L_cell_mm,
            t_wall_mm=t_wall_mm,
            k_s_W_mK=16.0,
            delta_levelset=0.0,
        ),
        fluid_A=FluidConfig(type='air', T_in_K=T_in_A_K, P_in_Pa=P_in_A_Pa, u_mps=6.0),
        fluid_B=FluidConfig(type='air', T_in_K=T_in_B_K, P_in_Pa=P_in_B_Pa, u_mps=6.0),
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


def _make_summary(
    cfg: ComputeConfig,
    *,
    Q_cold: float,
    dP_A: float,
    dP_B: float,
    T_out_A: float = 340.0,
    T_out_B: float = 385.0,
    formal: bool = True,
    exploration: bool = False,
    exceptions_used: list[str] | None = None,
    unapproved_rejects: list[str] | None = None,
    research_admitted: bool | None = None,
    drag_sources: dict | None = None,
) -> dict:
    if formal and exploration:
        raise ValueError('single-condition formal and exploration eligibility are mutually exclusive')
    exc_list = list(exceptions_used) if exceptions_used is not None else (['low_re_corners'] if exploration else [])
    rej_list = list(unapproved_rejects) if unapproved_rejects is not None else []
    admitted = bool(formal or exploration) if research_admitted is None else bool(research_admitted)
    perf = PerformanceResult(
        result_id='perf-1',
        source_result_id='res-1',
        metrics={
            'Q_A': _metric_record('Q_A', Q_cold * 1.0001, 'W'),
            'Q_B': _metric_record('Q_B', -Q_cold, 'W'),
            'dP_A': _metric_record('dP_A', dP_A, 'Pa'),
            'dP_B': _metric_record('dP_B', dP_B, 'Pa'),
            'T_out_A': _metric_record('T_out_A', T_out_A, 'K'),
            'T_out_B': _metric_record('T_out_B', T_out_B, 'K'),
            'energy_imbalance_rel': _metric_record('energy_imbalance_rel', 1e-5, '1'),
        },
        qualification={
            'definition': 'result_qualification_v1',
            'source_result_id': 'res-1',
            'design': {'eligible': formal},
            'optimization': {'passed': admitted, 'reasons': list(rej_list)},
        },
    )
    ds = drag_sources or {
        'A': {'mode': cfg.df_mode, 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
        'B': {'mode': cfg.df_mode, 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
    }
    elig = {
        'design_eligible': formal,
        'strict_optimization_passed': formal,
        'research_admitted': admitted,
        'formal_eligible': formal,
        'exploration_eligible': exploration,
        'exceptions_used': exc_list,
        'transfer_flags': [],
        'extrapolation_flags': [],
        'unapproved_rejects': rej_list,
        'drag_sources': ds,
    }
    return {
        'case_id': 'case-1',
        'result_id': 'res-1',
        'result_file': Path('results.h5'),
        'performance': perf,
        'config_snapshot': cfg.to_dict(),
        'acceptance': {'passed': admitted},
        'qualification': perf.qualification,
        'eligibility': elig,
        'drag_sources': ds,
    }


def _patch_fake_compact_batch(monkeypatch, handler):
    """Replace evaluate_compact_condition_batch in parametric_optimizer with a deterministic stub."""
    calls: list[dict] = []

    def fake_eval(
        conditions, *, output_dir, baseline=None, control=RunControl(), workers=None,
        on_update=None, pause_check=None, allow_nu_re_extrapolation=False, resume_saved=False,
        allow_low_re_corners=False, max_low_re_heat_share=0.05,
        allow_df_speed_admission=False, allow_calibration_transfer=False,
        mid_solve_checkpoint=True, low_re_eligibility_cap=0.05,
        include_low_re_margin=False, collect_water_subcooling_margin=False,
    ):
        assert baseline is None
        assert allow_nu_re_extrapolation is False
        assert 0.0 <= max_low_re_heat_share <= 1.0
        assert low_re_eligibility_cap == max_low_re_heat_share
        assert include_low_re_margin is allow_low_re_corners
        assert collect_water_subcooling_margin is True
        assert mid_solve_checkpoint is False
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        index = int(root.name.removeprefix('design_'))
        calls.append({
            'index': index,
            'output_dir': root,
            'conditions': conditions,
            'resume_saved': resume_saved,
            'allow_low_re_corners': allow_low_re_corners,
            'max_low_re_heat_share': max_low_re_heat_share,
            'low_re_eligibility_cap': low_re_eligibility_cap,
            'include_low_re_margin': include_low_re_margin,
            'allow_df_speed_admission': allow_df_speed_admission,
            'allow_calibration_transfer': allow_calibration_transfer,
        })
        if pause_check is not None and pause_check():
            raise PausedRun(root / 'batch.json')
        control.check_cancelled()
        if on_update is not None:
            on_update([
                {'condition_id': cid, 'status': 'running', 'stage': 'solve', 'reason': None}
                for cid, _, _, _ in conditions
            ])
        out = handler(index, conditions, root, resume_saved)
        if collect_water_subcooling_margin:
            for c_row in out.get('conditions', ()):
                if isinstance(c_row, dict) and 'water_subcooling_margin' not in c_row:
                    c_row['water_subcooling_margin'] = {'A': None, 'B': None}
        batch_inputs = [
            {
                'condition_id': cid,
                'config': cfg.to_dict(),
                'mass_flow_A_kg_s': float(ma),
                'mass_flow_B_kg_s': float(mb),
            }
            for cid, cfg, ma, mb in conditions
        ]
        (root / 'batch-input.json').write_text(json.dumps(batch_inputs, indent=2) + '\n', encoding='utf-8')
        batch_doc = {
            'format': 'condition_batch_v1',
            'backend': control.backend,
            'status': out['status'],
            'reason': out.get('reason'),
            'allow_nu_re_extrapolation': allow_nu_re_extrapolation,
            'allow_low_re_corners': allow_low_re_corners,
            'max_low_re_heat_share': max_low_re_heat_share,
            'allow_df_speed_admission': allow_df_speed_admission,
            'allow_calibration_transfer': allow_calibration_transfer,
            'conditions': out['conditions'],
        }
        (root / 'batch.json').write_text(json.dumps(batch_doc, indent=2) + '\n', encoding='utf-8')
        if on_update is not None:
            on_update([
                {'condition_id': row['condition_id'], 'status': row['status'], 'stage': row.get('stage'), 'reason': row.get('reason')}
                for row in out['conditions']
            ])
        control.report_progress(100)
        return out

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', fake_eval)
    return calls


def _completed_batch_result(conditions, metrics_fn, *, formal=True, exploration=False):
    summaries = {}
    cond_rows = []
    for cid, cfg, mdot_a, mdot_b in conditions:
        vals = metrics_fn(cid, cfg, mdot_a, mdot_b)
        row_formal = vals.pop('formal', formal)
        row_expl = vals.pop('exploration', exploration)
        summary = _make_summary(cfg, **vals, formal=row_formal, exploration=row_expl)
        summaries[cid] = summary
        cond_rows.append({
            'condition_id': cid,
            'status': 'completed',
            'stage': 'qualification',
            'reason': None,
            'eligibility': summary['eligibility'],
            'drag_sources': summary['drag_sources'],
            'water_subcooling_margin': {'A': None, 'B': None},
        })
    return {'status': 'completed', 'reason': None, 'conditions': cond_rows, 'summaries': summaries}


def _failed_batch_result(conditions, failure_kind='not_converged', reason='solve failed'):
    default_exc = {
        'choked_flow': 'ChokedFlowError',
        'water_state': 'WaterStateError',
        'not_converged': '_Unconverged',
        'applicability': 'ValueError',
        'preparation': 'ValueError',
        'other': 'FloatingPointError',
    }.get(failure_kind, 'ValueError')
    cond_reason = reason if ':' in reason else f'{default_exc}: {reason}'
    cond_rows = [
        {
            'condition_id': cid,
            'status': 'failed',
            'stage': 'prepare' if failure_kind == 'preparation' else 'solve',
            'failure_kind': failure_kind,
            'reason': cond_reason,
            'eligibility': {'formal_eligible': False, 'exploration_eligible': False},
            'water_subcooling_margin': {'A': None, 'B': None},
        }
        for cid, _, _, _ in conditions
    ]
    return {
        'status': 'failed',
        'reason': 'One or more conditions failed; no aggregate objectives',
        'conditions': cond_rows,
        'summaries': {},
    }


def test_screen_candidates_matches_check_analytic_feasibility_exactly():
    """Fast vectorized pool screening must match element-wise check_analytic_feasibility 100%."""
    base = ComputeConfig()
    # P-1 D+YZ 2-condition experimental space.
    p1_c1 = ComputeConfig(
        geometry=GeometryConfig(
            tpms='Gyroid', L_dom_m=0.182, H_dom_m=0.042, Lz_m=0.042,
            L_cell_mm=7.0, t_wall_mm=0.6, k_s_W_mK=16.0, delta_levelset=0.0,
        ),
        fluid_A=FluidConfig(type='air', T_in_K=422.06, P_in_Pa=192362.0, u_mps=10.0),
        fluid_B=FluidConfig(type='water', T_in_K=300.04, P_in_Pa=101973.0, u_mps=0.15),
        solver=SolverConfig(Nx=52, Ny=24, Nz=9),
        flags=replace(base.flags, port_wall_refine=False, fixed_port_x_cells=(2, 12, 24, 12, 2)),
        df_mode='experimental',
    )
    p1_c2 = replace(
        p1_c1,
        fluid_A=replace(p1_c1.fluid_A, T_in_K=404.39, P_in_Pa=220467.0),
        fluid_B=replace(p1_c1.fluid_B, T_in_K=304.04, P_in_Pa=103117.0),
    )
    sp1 = build_parametric_space(
        [('G08', p1_c1, 0.02276915, 0.08603349), ('G10', p1_c2, 0.02732298, 0.10754187)],
        variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'w_frac'),
        bounds=((0.14, 0.24), (0.036, 0.056), (0.036, 0.056), (0.18, 0.28)),
        port_template={
            'kind': 'partial_template',
            'side_B': {'dir': 3, 'in_ctr_frac': 154.0 / 182.0, 'out_ctr_frac': 28.0 / 182.0,
                       'in_w_frac': 42.0 / 182.0, 'out_w_frac': 42.0 / 182.0},
        },
        arrangement='cross',
        allow_low_re_corners=True,
        allow_df_speed_admission=False,
        allow_calibration_transfer=True,
    )
    pts1 = sp1.lower + opt._sobol_block_unit(4, 7, 64) * (sp1.upper - sp1.lower)
    ref1 = sp1.build_capacity_reference()
    fast1 = sp1.screen_candidates(pts1, capacity_reference=ref1)
    exact1 = np.asarray([sp1.check_analytic_feasibility(p)['feasible'] for p in pts1], dtype=bool)
    np.testing.assert_array_equal(fast1, exact1)

    # P-2 experimental variable-cell space with M_max_kg and 1c=True.
    p2_cfg = _air_3d_config(Lz_m=0.48, Nx=16, Ny=8, Nz=8, df_mode='experimental')
    sp2 = build_parametric_space(
        [('C1', p2_cfg, 0.877528, 1.211560), ('C2', p2_cfg, 0.6142696, 0.848092)],
        variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'L_cell_mm', 't_wall_mm'),
        bounds=((0.7, 1.3), (0.35, 0.65), (0.35, 0.65), (5.0, 8.0), (0.3, 0.6)),
        port_template='full_open',
        arrangement='cross',
        allow_low_re_corners=True,
        allow_df_speed_admission=True,
        allow_calibration_transfer=True,
        M_max_kg=650.0,
    )
    pts2 = sp2.lower + opt._sobol_block_unit(5, 7, 64) * (sp2.upper - sp2.lower)
    ref2 = sp2.build_capacity_reference()
    fast2 = sp2.screen_candidates(pts2, capacity_reference=ref2)
    exact2 = np.asarray([sp2.check_analytic_feasibility(p)['feasible'] for p in pts2], dtype=bool)
    np.testing.assert_array_equal(fast2, exact2)


def test_hypervolume_monotonic_recomputation_and_botorch_parity():
    ref = [0.95, -1.05]
    assert opt.compute_hypervolume([], None) is None
    assert opt.compute_hypervolume([], ref) == 0.0
    seq = [
        ([1.2, -0.8], False),   # infeasible -> ignored
        ([0.9, -0.5], True),    # below ref_u -> 0
        ([1.2, -0.8], True),
        ([1.1, -0.5], True),
        ([1.5, -0.9], True),
        ([1.15, -0.85], True),  # dominated -> HV unchanged
        ([1.6, -0.4], True),    # dominates all -> HV jumps
    ]
    hvs = []
    for k in range(1, len(seq) + 1):
        Y = [item[0] for item in seq[:k]]
        F = [item[1] for item in seq[:k]]
        hvs.append(opt.compute_hypervolume(Y, ref, feasible_mask=F))
    assert hvs[0] == 0.0 and hvs[1] == 0.0
    assert all(b >= a for a, b in zip(hvs, hvs[1:]))
    assert hvs[-1] == pytest.approx((1.6 - 0.95) * (-0.4 - (-1.05)), rel=1e-12, abs=1e-12)

    try:
        import torch
        from botorch.utils.multi_objective.hypervolume import Hypervolume
        from botorch.utils.multi_objective.pareto import is_non_dominated
    except ImportError:
        return
    Y_t = torch.tensor([[1.2, -0.8], [1.1, -0.5], [1.5, -0.9], [1.35, -0.65]], dtype=torch.float64)
    hv_bt = Hypervolume(ref_point=torch.tensor(ref, dtype=torch.float64)).compute(Y_t[is_non_dominated(Y_t)])
    hv_np = opt.compute_hypervolume(Y_t.numpy(), ref)
    assert hv_np == pytest.approx(hv_bt, rel=1e-12, abs=1e-12)


def test_propose_parametric_bo_three_column_m1_and_outlet_constraints():
    """Real BoTorch qLogNEHVI must accept 3-column M1 and 4-column M1+outlet without tensor errors."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560), ('C2', cfg, 0.6142696, 0.848092)]
    space = build_parametric_space(
        conds,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.7, 1.3), (0.35, 0.65), (0.35, 0.65)),
        port_template='full_open',
        arrangement='cross',
    )
    req_m1 = validate_parametric_requirements({
        'objective_mode': 'pareto_q_dp',
        'heat_aggregation': 'mean_ratio',
        'conditions': {
            'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0},
            'C2': {'Q_min_W': 45000.0, 'dP_A_max_Pa': 15000.0, 'dP_B_max_Pa': 10000.0},
        },
    }, ('C1', 'C2'))
    req_m1_out = validate_parametric_requirements({
        'objective_mode': 'pareto_q_dp',
        'heat_aggregation': 'mean_ratio',
        'conditions': {
            'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0, 'T_out_A_max_K': 360.0},
            'C2': {'Q_min_W': 45000.0, 'dP_A_max_Pa': 15000.0, 'dP_B_max_Pa': 10000.0, 'T_out_A_max_K': 360.0},
        },
    }, ('C1', 'C2'))

    init_x, _, _, _ = opt.select_initial_designs(space, n_init=4, seed=7)
    Y_3col = np.array([
        [1.10, -0.75, -0.05],
        [1.25, -0.88, -0.15],
        [0.95, -0.60, 0.08],
        [1.30, -1.10, -0.20],
    ], dtype=np.float64)
    cand3, stats3 = opt._propose_parametric_bo(
        space, init_x, Y_3col, req_m1, [0.95, -1.05],
        method='qlognehvi', q_batch=1, seed=8, evaluated_X=init_x, failed_X=np.empty((0, 3)),
        anchors_X=init_x[:2], pool_global=128, pool_local=32, pool_max_global=256,
    )
    assert cand3.shape == (1, 3) and np.all(np.isfinite(cand3))
    assert np.all(cand3[0] >= space.lower) and np.all(cand3[0] <= space.upper)
    assert stats3['pool_feasible'] >= 1

    Y_4col = np.column_stack((Y_3col, np.array([-0.05, -0.02, 0.01, -0.03])))
    cand4, _ = opt._propose_parametric_bo(
        space, init_x, Y_4col, req_m1_out, [0.95, -1.05],
        method='qlognehvi', q_batch=2, seed=9, evaluated_X=init_x, failed_X=np.empty((0, 3)),
        anchors_X=init_x[:2], pool_global=128, pool_local=32, pool_max_global=256,
    )
    assert cand4.shape == (2, 3) and np.all(np.isfinite(cand4))
    assert not np.array_equal(cand4[0], cand4[1])


def test_active_constraint_discrete_pool_returns_feasible_optimum(monkeypatch):
    """Real V_max_m3 constraint on a fixed table matches independent feasibility and exact discrete argmax."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')
    import torch
    from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
    from botorch.acquisition.multi_objective.objective import IdentityMCMultiOutputObjective
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.sampling.normal import SobolQMCNormalSampler
    from gpytorch.mlls import ExactMarginalLogLikelihood

    cfg = _air_3d_config(Lz_m=0.5)
    v_cap = 0.25  # L_dom * H_dom * 0.5 <= 0.25 -> L * H <= 0.50 (unconstrained max = 0.845).
    space = build_parametric_space(
        [('C1', cfg, 0.877528, 1.211560)],
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        port_template='full_open',
        arrangement='cross',
        V_max_m3=v_cap,
    )
    req = validate_parametric_requirements({
        'objective_mode': 'pareto_q_dp',
        'V_max_m3': v_cap,
        'conditions': {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}},
    }, ('C1',))

    X_train = np.array([[0.75, 0.40], [0.80, 0.55], [1.10, 0.40], [0.95, 0.48]], dtype=np.float64)
    u_train = (X_train - space.lower) / (space.upper - space.lower)
    Y_train = np.column_stack((1.0 + 0.8 * u_train[:, 0], -(0.9 - 0.5 * u_train[:, 1])))

    # Fixed candidate table mixing infeasible points (including unconstrained optimum [1.28, 0.64])
    # and feasible points; independently determine feasible subset without calling build_filtered_candidate_pool.
    fixed_phys = np.array([
        [0.72, 0.36],  # V=0.1296 <= 0.25 (feasible)
        [0.85, 0.50],  # V=0.2125 <= 0.25 (feasible)
        [1.00, 0.49],  # V=0.2450 <= 0.25 (feasible, near active boundary)
        [1.22, 0.40],  # V=0.2440 <= 0.25 (feasible, high L)
        [0.78, 0.63],  # V=0.2457 <= 0.25 (feasible, high H)
        [1.05, 0.50],  # V=0.2625 > 0.25 (infeasible)
        [1.20, 0.55],  # V=0.3300 > 0.25 (infeasible)
        [1.28, 0.64],  # V=0.4096 > 0.25 (infeasible unconstrained optimum)
    ], dtype=np.float64)
    fixed_unit = (fixed_phys - space.lower) / (space.upper - space.lower)
    indep_feas_mask = (fixed_phys[:, 0] * fixed_phys[:, 1] * cfg.geometry.Lz_m) <= v_cap
    assert list(indep_feas_mask) == [True, True, True, True, True, False, False, False]
    indep_feas_unit = fixed_unit[indep_feas_mask]
    indep_feas_phys = fixed_phys[indep_feas_mask]

    monkeypatch.setattr(opt, '_sobol_block_unit', lambda dim, seed, count, skip=0: fixed_unit[:count].copy())
    proposed, stats = opt._propose_parametric_bo(
        space, X_train, Y_train, req, [0.95, -1.05],
        method='qlognehvi', q_batch=1, seed=11, evaluated_X=X_train, failed_X=np.empty((0, 2)),
        anchors_X=None, pool_global=len(fixed_unit), pool_local=0, pool_max_global=len(fixed_unit),
    )
    assert stats['excluded_analytic'] == 3 and stats['pool_feasible'] == 5
    assert float(proposed[0, 0] * proposed[0, 1] * cfg.geometry.Lz_m) <= v_cap + 1e-12

    # Independently evaluate acquisition over the exact raw feasible subset (catching any over-filtering).
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        train_x_t = torch.tensor(u_train, dtype=torch.double)
        train_y_t = torch.tensor(Y_train, dtype=torch.double)
        model = SingleTaskGP(train_x_t, train_y_t, outcome_transform=Standardize(m=2))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([128]), seed=11)
        acqf = qLogNoisyExpectedHypervolumeImprovement(
            model=model,
            ref_point=[0.95, -1.05],
            X_baseline=train_x_t,
            sampler=sampler,
            objective=IdentityMCMultiOutputObjective(outcomes=[0, 1]),
            constraints=[lambda Z: 1.0 - Z[..., 0], lambda Z: -Z[..., 1] - 1.0],
            prune_baseline=True,
        )
        with torch.no_grad():
            vals = acqf(torch.tensor(indep_feas_unit, dtype=torch.double).unsqueeze(1)).detach().cpu().numpy()
    best_idx = int(np.argmax(vals))
    np.testing.assert_allclose(proposed[0], indep_feas_phys[best_idx], rtol=0.0, atol=1e-12)


def test_failure_exclusion_radius_and_pool_exhaustion(monkeypatch):
    cfg = _air_3d_config()
    space = build_parametric_space(
        [('C1', cfg, 0.877528, 1.211560)],
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        port_template='full_open',
        arrangement='cross',
    )
    failed_pt = np.array([[1.0, 0.5]], dtype=np.float64)
    pool_u, _, stats = opt.build_filtered_candidate_pool(
        space,
        seed=7,
        evaluated_X=failed_pt,
        failed_X=failed_pt,
        anchors_X=None,
        q_batch=1,
        failure_exclusion_radius=0.25,
        pool_global=256,
        pool_local=0,
        pool_max_global=512,
    )
    assert stats['excluded_failure_radius'] > 0
    fail_u = (failed_pt - space.lower) / (space.upper - space.lower)
    direct_linf = np.max(np.abs(pool_u - fail_u[0]), axis=1)
    assert float(np.min(direct_linf)) > 0.25

    # Feed fixed raw candidates with exact == r, < r, and > r through the REAL build_filtered_candidate_pool!
    raw_boundary = np.array([
        [0.5 + 0.25, 0.5],           # exact L_inf == 0.25 -> must be excluded (fails if '>' mutated to '>=')
        [0.5 + 0.25 - 1e-12, 0.5],   # L_inf < 0.25 -> excluded
        [0.5 + 0.25 + 1e-9, 0.5],    # L_inf > 0.25 -> kept
        [0.5, 0.5 - 0.25],           # exact L_inf == 0.25 on axis 1 -> excluded
        [0.5, 0.5 - 0.25 - 1e-9],    # L_inf > 0.25 on axis 1 -> kept
    ], dtype=np.float64)
    with monkeypatch.context() as mp:
        mp.setattr(opt, '_sobol_block_unit', lambda dim, seed, count, skip=0: raw_boundary[:count].copy())
        kept_u, _, b_stats = opt.build_filtered_candidate_pool(
            space,
            seed=7,
            evaluated_X=failed_pt,
            failed_X=failed_pt,
            anchors_X=None,
            q_batch=1,
            failure_exclusion_radius=0.25,
            pool_global=len(raw_boundary),
            pool_local=0,
            pool_max_global=len(raw_boundary),
        )
    assert b_stats['excluded_failure_radius'] == 3
    assert b_stats['pool_feasible'] == 2
    np.testing.assert_allclose(kept_u, raw_boundary[[2, 4]], rtol=0.0, atol=0.0)

    # When failure radius covers the entire unit cube around center (0.5, 0.5), pool exhausts cleanly.
    with pytest.raises(opt._CandidatePoolExhausted) as exc_info:
        opt.build_filtered_candidate_pool(
            space,
            seed=7,
            evaluated_X=failed_pt,
            failed_X=failed_pt,
            anchors_X=None,
            q_batch=1,
            failure_exclusion_radius=0.60,
            pool_global=64,
            pool_local=0,
            pool_max_global=128,
        )
    assert exc_info.value.stats['rounds_used'] == 3
    assert exc_info.value.stats['pool_feasible'] == 0


def test_min_mass_vs_min_volume_opposing_point_pair(tmp_path, monkeypatch):
    """Design A has smaller envelope volume but higher solid mass than design B."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    # Point A: smaller volume (0.8*0.4*0.4 = 0.128 m3), thick wall / small cell (L=5, t=0.6 -> lower eps -> heavier).
    # Point B: larger volume (1.0*0.45*0.45 = 0.2025 m3), thin wall / large cell (L=8, t=0.3 -> higher eps -> lighter).
    pt_a = [0.80, 0.40, 0.40, 5.0, 0.6]
    pt_b = [1.00, 0.45, 0.45, 8.0, 0.3]

    def handler(index, conditions, root, resume_saved):
        return _completed_batch_result(
            conditions,
            lambda cid, c, ma, mb: {'Q_cold': 80000.0, 'dP_A': 12000.0, 'dP_B': 6000.0},
        )

    _patch_fake_compact_batch(monkeypatch, handler)
    base_limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    common = dict(
        variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'L_cell_mm', 't_wall_mm'),
        bounds=((0.7, 1.3), (0.35, 0.65), (0.35, 0.65), (5.0, 8.0), (0.3, 0.6)),
        port_template='full_open',
        arrangement='cross',
        method='sobol',
        n_init=2,
        n_iter=0,
        seed=7,
        initial_candidates=[pt_a, pt_b],
        workers=1,
    )
    res_vol = opt.run_parametric_optimization(
        conds, output_dir=tmp_path / 'vol',
        parametric_requirements={'objective_mode': 'min_volume', 'conditions': base_limits},
        **common,
    )
    res_mass = opt.run_parametric_optimization(
        conds, output_dir=tmp_path / 'mass',
        parametric_requirements={'objective_mode': 'min_mass', 'conditions': base_limits},
        **common,
    )
    vol_a = res_vol['history'][0]['objectives']['envelope_volume_m3']
    vol_b = res_vol['history'][1]['objectives']['envelope_volume_m3']
    mass_a = res_mass['history'][0]['objectives']['core_mass_kg']
    mass_b = res_mass['history'][1]['objectives']['core_mass_kg']
    assert vol_a < vol_b
    assert mass_b < mass_a
    assert res_vol['coarse_pareto_indices'] == [0]
    assert res_mass['coarse_pareto_indices'] == [1]
    assert res_vol['hypervolume_status'] == 'not_applicable'
    assert res_mass['hypervolume_status'] == 'not_applicable'


def test_four_condition_light_passthrough_and_drag_consistency(tmp_path, monkeypatch):
    """4-condition pass-through records all checks, coarse eligibility, and no baseline or verified recs."""
    cfg = _air_3d_config()
    conds = [
        ('C1', cfg, 0.88, 1.21),
        ('C2', replace(cfg, fluid_A=replace(cfg.fluid_A, T_in_K=410.0)), 0.75, 1.05),
        ('C3', replace(cfg, fluid_A=replace(cfg.fluid_A, T_in_K=400.0)), 0.62, 0.85),
        ('C4', replace(cfg, fluid_A=replace(cfg.fluid_A, T_in_K=390.0)), 0.50, 0.70),
    ]
    limits = {
        cid: {'Q_min_W': 40000.0 + 5000.0 * i, 'dP_A_max_Pa': 30000.0, 'dP_B_max_Pa': 20000.0}
        for i, (cid, _, _, _) in enumerate(conds)
    }

    def handler(index, batch_conds, root, resume_saved):
        assert len(batch_conds) == 4
        return _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {
                'Q_cold': 60000.0 + 10000.0 * c.geometry.L_dom_m,
                'dP_A': 12000.0 + 4000.0 * ma,
                'dP_B': 6000.0 + 2000.0 * mb,
            },
        )

    _patch_fake_compact_batch(monkeypatch, handler)
    report = opt.run_parametric_optimization(
        conds,
        output_dir=tmp_path / 'four_cond',
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.7, 1.3), (0.35, 0.65), (0.35, 0.65)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        method='sobol',
        n_init=2,
        n_iter=2,
        seed=7,
        workers=1,
    )
    assert report['format'] == 'optimization_parametric_v1'
    assert report['status'] == 'completed'
    assert 'baseline' not in report and report['baseline_batches'] == 0
    assert report['verification_coverage'] == 'none'
    assert report['recommendation_track'] == 'not_final_checked'
    assert report['n_evaluated'] == 4 and report['n_usable'] == 4 and report['n_feasible'] == 4
    assert report['usable_fraction'] == 1.0
    assert report['hypervolume_status'] == 'available' and report['hypervolume'] > 0.0
    assert len(report['hypervolume_history']) == 4
    assert all(b >= a for a, b in zip(report['hypervolume_history'], report['hypervolume_history'][1:]))
    for row in report['history']:
        assert set(row['constraint_checks']) == {'C1', 'C2', 'C3', 'C4'}
        assert row['point_verification_status'] == 'pending_fine_check'
        assert 'failure_kind' not in row


def test_zero_feasible_proposals_and_nearest_infeasible_diagnostic(tmp_path, monkeypatch):
    """When all usable observations are infeasible, BO still proposes and records nearest infeasible."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 200000.0, 'dP_A_max_Pa': 5000.0, 'dP_B_max_Pa': 5000.0}}

    # Design 0: dP_A=10000 (res=1.0), Design 1: dP_A=7500 (res=0.5 -> smallest violation).
    dp_by_idx = {0: 10000.0, 1: 7500.0, 2: 9000.0}

    def handler(index, batch_conds, root, resume_saved):
        return _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {'Q_cold': 150000.0, 'dP_A': dp_by_idx.get(index, 8000.0), 'dP_B': 4000.0},
        )

    _patch_fake_compact_batch(monkeypatch, handler)
    has_botorch = True
    try:
        import botorch  # noqa: F401
    except ImportError:
        has_botorch = False
        monkeypatch.setattr(opt, '_bo_versions', lambda: {'botorch': 'stub'})
        captured_anchors = []

        def stub_propose(space, X, Y, req, ref, **kwargs):
            captured_anchors.append(kwargs.get('anchors_X'))
            assert kwargs['anchors_X'].shape[0] == 0
            return np.asarray([0.5 * (space.lower + space.upper)], dtype=np.float64), {
                'pool_total': 64, 'pool_feasible': 64, 'excluded_dedupe': 0,
                'excluded_failure_radius': 0, 'excluded_analytic': 0,
                'rejection_counts': opt._empty_stage_rejection_counts(),
                'replaced_feasible': 0,
                'rounds_used': 1, 'rounds': [],
                'has_feasible_anchors': False, 'exclusion_ratio': 0.0,
                'acq_values': [-10.0], 'base_acq_values': [-10.0],
                'failure_model_active': False, 'failure_fit_elapsed_s': 0.0, 'failure_eval_elapsed_s': 0.0,
                'failure_train_usable': int(len(X)), 'failure_train_failed': 0,
                'failure_margin_channels': [], 'failure_residual_active': False,
                'failure_guard_mode': 'inactive', 'failure_p_min': None,
                'selected_p_usable': None, 'selected_log_p_usable': None, 'pool_p_usable_summary': None,
                'prescreen_elapsed_s': 0.0, 'fit_elapsed_s': 0.0, 'acq_elapsed_s': 0.0,
            }

        monkeypatch.setattr(opt, '_propose_parametric_bo', stub_propose)

    report = opt.run_parametric_optimization(
        conds,
        output_dir=tmp_path / 'zero_feas',
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        method='qlognehvi',
        n_init=2,
        n_iter=1,
        seed=7,
        workers=1,
    )
    assert report['status'] == 'completed'
    assert report['n_usable'] == 3 and report['n_feasible'] == 0
    assert report['coarse_pareto_indices'] == [] and report['pareto_indices'] == []
    assert report['nearest_infeasible_index'] == 1
    assert report['ref_point'] == [0.95, -1.05]
    assert report['hypervolume'] == 0.0 and report['hypervolume_status'] == 'available'
    assert report['analytic_prescreen']['iterations'][0]['has_feasible_anchors'] is False
    if not has_botorch:
        assert len(captured_anchors) == 1


def test_all_failed_and_fewer_than_two_usable_hv_unavailable(tmp_path, monkeypatch):
    """Fewer than 2 distinct usable initial points stop BO with ref_point=None and HV unavailable."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    monkeypatch.setattr(opt, '_bo_versions', lambda: {'botorch': 'stub'})
    monkeypatch.setattr(
        opt, '_propose_parametric_bo',
        lambda *a, **k: pytest.fail('BO must not propose with < 2 usable initial designs'),
    )

    # Case 1: all 3 initial designs fail with applicability/choked_flow.
    _patch_fake_compact_batch(
        monkeypatch,
        lambda index, batch_conds, root, resume_saved: _failed_batch_result(
            batch_conds, failure_kind='choked_flow' if index == 0 else 'applicability', reason='failed',
        ),
    )
    r_all_fail = opt.run_parametric_optimization(
        conds,
        output_dir=tmp_path / 'all_fail',
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        method='qlognehvi',
        n_init=3,
        n_iter=2,
        seed=7,
        workers=1,
    )
    assert r_all_fail['status'] == 'failed'
    assert r_all_fail['stop_reason'] == 'insufficient_usable_initial_designs'
    assert r_all_fail['n_usable'] == 0 and r_all_fail['n_failed'] == 3
    assert r_all_fail['ref_point'] is None
    assert r_all_fail['hypervolume'] is None and r_all_fail['hypervolume_status'] == 'unavailable'
    assert r_all_fail['failure_counts']['choked_flow'] == 1
    assert r_all_fail['failure_counts']['applicability'] == 2
    assert all(row['objectives'] is None and row['model_y'] is None for row in r_all_fail['history'])

    # Case 2: only 1 usable design out of 3 -> still < 2, BO stops and HV unavailable.
    _patch_fake_compact_batch(
        monkeypatch,
        lambda index, batch_conds, root, resume_saved: (
            _completed_batch_result(
                batch_conds,
                lambda cid, c, ma, mb: {'Q_cold': 80000.0, 'dP_A': 12000.0, 'dP_B': 6000.0},
            )
            if index == 0
            else _failed_batch_result(batch_conds, failure_kind='not_converged')
        ),
    )
    r_one = opt.run_parametric_optimization(
        conds,
        output_dir=tmp_path / 'one_usable',
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        method='qlognehvi',
        n_init=3,
        n_iter=2,
        seed=7,
        workers=1,
    )
    assert r_one['status'] == 'failed'
    assert r_one['stop_reason'] == 'insufficient_usable_initial_designs'
    assert r_one['n_usable'] == 1 and r_one['n_failed'] == 2
    assert r_one['ref_point'] is None
    assert r_one['hypervolume'] is None and r_one['hypervolume_status'] == 'unavailable'


def test_consecutive_non_analytic_failures_stop_at_k5(tmp_path, monkeypatch):
    """Five consecutive non-analytic failures stop the study with reason in optimization.json."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}

    # Design 0 succeeds, design 1 fails, design 2 succeeds (resets streak!), designs 3..7 fail (5 in a row -> stop!).
    def handler(index, batch_conds, root, resume_saved):
        if index in (0, 2):
            return _completed_batch_result(
                batch_conds,
                lambda cid, c, ma, mb: {'Q_cold': 80000.0, 'dP_A': 12000.0, 'dP_B': 6000.0},
            )
        return _failed_batch_result(batch_conds, failure_kind='water_state', reason='water phase check failed')

    _patch_fake_compact_batch(monkeypatch, handler)
    report = opt.run_parametric_optimization(
        conds,
        output_dir=tmp_path / 'k5_stop',
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        method='sobol',
        n_init=3,
        n_iter=10,
        seed=7,
        workers=1,
    )
    assert report['status'] == 'completed'  # 2 usable points preserved
    assert report['stop_reason'] == 'consecutive_non_analytic_failures'
    assert '5 consecutive non-analytic' in report['reason']
    assert report['n_evaluated'] == 8 and report['n_usable'] == 2 and report['n_failed'] == 6
    assert report['consecutive_non_analytic_failures'] == 5
    saved = json.loads((tmp_path / 'k5_stop/optimization.json').read_text(encoding='utf-8'))
    assert saved['stop_reason'] == 'consecutive_non_analytic_failures'


def test_p2_lz_050_6_04_preparation_hard_window_negative():
    """P-2 Lz=0.50 m, 6/0.4 mm C2 (u=3.8995 < 3.9128 m/s) is rejected by both pre-screen and native prep."""
    from tm1.preprocess.api import prepare_fixed_mass_flow_case

    cfg = _air_3d_config(Lz_m=0.50, L_cell_mm=6.0, t_wall_mm=0.4, Nx=16, Ny=8, Nz=8, df_mode='experimental')
    conds = [('C2', cfg, 0.6142696, 0.848092)]
    space = build_parametric_space(
        conds,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m', 'L_cell_mm', 't_wall_mm'),
        bounds=((0.7, 1.3), (0.35, 0.65), (0.35, 0.65), (5.0, 8.0), (0.3, 0.6)),
        port_template='full_open',
        arrangement='cross',
        allow_low_re_corners=True,
        allow_df_speed_admission=True,
        allow_calibration_transfer=True,
    )
    verdict = space.check_analytic_feasibility([1.0, 0.5, 0.50, 6.0, 0.4])
    assert verdict['feasible'] is False
    assert verdict['speed_window_used'] == 'application_u_mps'
    assert any('application_u_mps' in reason for reason in verdict['reasons'])
    assert verdict['inlet_speeds_mps']['C2']['A'] == pytest.approx(3.899481, rel=1e-4)

    # Native preparation also enforces the hard application_u_mps window directly.
    with pytest.raises(ValueError, match='3.91282<=u<=24.5492'):
        prepare_fixed_mass_flow_case(cfg, mass_flow_A_kg_s=0.6142696, mass_flow_B_kg_s=0.848092, case_id='p2-neg')


def test_json_and_resume_reject_low_re_or_high_re_policy_bypass(tmp_path, monkeypatch):
    """Direct API, route schema, resume, and repeat reject invalid low-Re (>1) or high-Re switch bypass."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    req = {'objective_mode': 'pareto_q_dp', 'conditions': limits}
    _patch_fake_compact_batch(
        monkeypatch,
        lambda index, batch_conds, root, resume_saved: _completed_batch_result(
            batch_conds, lambda cid, c, ma, mb: {'Q_cold': 80000.0, 'dP_A': 12000.0, 'dP_B': 6000.0},
        ),
    )

    # Direct API rejections: > 1.0 low-Re share or forbidden high-Re switch.
    with pytest.raises(ValueError, match='fraction from 0 to 1'):
        opt.run_parametric_optimization(
            conds, output_dir=tmp_path / 'bad_low_re',
            variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements=req, method='sobol', n_init=2, n_iter=0,
            allow_low_re_corners=True, max_low_re_heat_share=1.05, workers=1,
        )
    with pytest.raises(ValueError, match='allow_nu_re_extrapolation'):
        opt.run_parametric_optimization(
            conds, output_dir=tmp_path / 'bad_high_re',
            variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements=req, method='sobol', n_init=2, n_iter=0,
            allow_nu_re_extrapolation=True, workers=1,
        )

    # Create a valid archive under uncapped default (1.0), then tamper with JSON files on disk.
    src_dir = tmp_path / 'valid_src'
    rep_valid = opt.run_parametric_optimization(
        conds, output_dir=src_dir,
        variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements=req, method='sobol', n_init=2, n_iter=0,
        allow_low_re_corners=True, workers=1,
    )
    assert rep_valid['max_low_re_heat_share'] == 1.0
    assert rep_valid['parametric_space']['max_low_re_heat_share'] == 1.0
    orig_input = (src_dir / 'optimization-input.json').read_text(encoding='utf-8')
    orig_report = (src_dir / 'optimization.json').read_text(encoding='utf-8')

    tamper_cases = [
        ('max_low_re_heat_share', 1.08),
        ('allow_nu_re_extrapolation', True),
    ]
    for key, bad_val in tamper_cases:
        tampered = tmp_path / f'tamper_{key}'
        tampered.mkdir()
        inp = json.loads(orig_input)
        rep = json.loads(orig_report)
        inp[key] = bad_val
        rep[key] = bad_val
        inp['parametric_space'][key] = bad_val
        rep['parametric_space'][key] = bad_val
        (tampered / 'optimization-input.json').write_text(json.dumps(inp), encoding='utf-8')
        (tampered / 'optimization.json').write_text(json.dumps(rep), encoding='utf-8')

        with pytest.raises(ValueError, match='allow_nu_re_extrapolation|fraction from 0 to 1'):
            opt.resume_parametric_optimization(tampered / 'optimization.json', output_dir=tmp_path / f'res_{key}')
        with pytest.raises(ValueError, match='allow_nu_re_extrapolation|fraction from 0 to 1'):
            opt.repeat_parametric_optimization(
                tampered / 'optimization-input.json',
                output_dir=tmp_path / f'rep_{key}',
                on_output_created=lambda p: None,
            )
        assert not (tmp_path / f'res_{key}').exists()
        assert not (tmp_path / f'rep_{key}').exists()

    # Single-side top-level vs parametric_space policy conflicts must fail before creating output_dir.
    for tag, top_val, space_val in (('top_1_space_005', 1.0, 0.05), ('top_005_space_1', 0.05, 1.0)):
        conflict = tmp_path / f'conflict_{tag}'
        conflict.mkdir()
        inp = json.loads(orig_input)
        rep = json.loads(orig_report)
        inp['max_low_re_heat_share'] = top_val
        inp['parametric_space']['max_low_re_heat_share'] = space_val
        rep['max_low_re_heat_share'] = top_val
        rep['parametric_space']['max_low_re_heat_share'] = space_val
        (conflict / 'optimization-input.json').write_text(json.dumps(inp), encoding='utf-8')
        (conflict / 'optimization.json').write_text(json.dumps(rep), encoding='utf-8')

        with pytest.raises(ValueError, match='conflicts with parametric_space'):
            opt.resume_parametric_optimization(conflict / 'optimization.json', output_dir=tmp_path / f'res_{tag}')
        with pytest.raises(ValueError, match='conflicts with parametric_space'):
            opt.repeat_parametric_optimization(
                conflict / 'optimization-input.json',
                output_dir=tmp_path / f'rep_{tag}',
                on_output_created=lambda p: None,
            )
        assert not (tmp_path / f'res_{tag}').exists()
        assert not (tmp_path / f'rep_{tag}').exists()

    # Saved batch.json rejects bool or string max_low_re_heat_share and non-bool flags before output creation.
    import shutil
    d0_rel = rep_valid['history'][0]['directory']
    for tag, field_key, bad_batch_val, msg in (
        ('bool_share', 'max_low_re_heat_share', True, 'finite number'),
        ('str_share', 'max_low_re_heat_share', '1.0', 'finite number'),
        ('str_flag', 'allow_low_re_corners', 'true', 'must be a boolean'),
        ('int_flag', 'allow_low_re_corners', 1, 'must be a boolean'),
    ):
        bad_arc = tmp_path / f'bad_batch_{tag}'
        shutil.copytree(src_dir, bad_arc)
        batch_path = bad_arc / d0_rel / 'batch.json'
        bdoc = json.loads(batch_path.read_text(encoding='utf-8'))
        bdoc[field_key] = bad_batch_val
        batch_path.write_text(json.dumps(bdoc), encoding='utf-8')

        with pytest.raises(ValueError, match=msg):
            opt.resume_parametric_optimization(bad_arc / 'optimization.json', output_dir=tmp_path / f'res_b_{tag}')
        assert not (tmp_path / f'res_b_{tag}').exists()

    # Missing max_low_re_heat_share in batch.json must be rejected when allow_low_re_corners is True (even at 0.05).
    for cap_tag, cap_val in (('on_005', 0.05), ('on_100', 1.0)):
        miss_src = tmp_path / f'miss_src_{cap_tag}'
        rep_miss = opt.run_parametric_optimization(
            conds, output_dir=miss_src,
            variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements=req, method='sobol', n_init=2, n_iter=0,
            allow_low_re_corners=True, max_low_re_heat_share=cap_val, workers=1,
        )
        bm_path = miss_src / rep_miss['history'][0]['directory'] / 'batch.json'
        bm = json.loads(bm_path.read_text(encoding='utf-8'))
        bm.pop('max_low_re_heat_share', None)
        bm_path.write_text(json.dumps(bm), encoding='utf-8')
        with pytest.raises(ValueError, match='missing max_low_re_heat_share'):
            opt.resume_parametric_optimization(miss_src / 'optimization.json', output_dir=tmp_path / f'res_miss_{cap_tag}')
        assert not (tmp_path / f'res_miss_{cap_tag}').exists()

    # Reverse partial omission (allow_low_re_corners missing while max_low_re_heat_share is present) must fail.
    for cap_tag, cap_val in (('off_005', 0.05), ('off_100', 1.0)):
        rev_src = tmp_path / f'rev_miss_src_{cap_tag}'
        rep_rev = opt.run_parametric_optimization(
            conds, output_dir=rev_src,
            variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements=req, method='sobol', n_init=2, n_iter=0,
            allow_low_re_corners=False, max_low_re_heat_share=cap_val, workers=1,
        )
        br_path = rev_src / rep_rev['history'][0]['directory'] / 'batch.json'
        br = json.loads(br_path.read_text(encoding='utf-8'))
        br.pop('allow_low_re_corners', None)
        br_path.write_text(json.dumps(br), encoding='utf-8')
        with pytest.raises(ValueError, match='missing allow_low_re_corners'):
            opt.resume_parametric_optimization(rev_src / 'optimization.json', output_dir=tmp_path / f'res_rev_{cap_tag}')
        assert not (tmp_path / f'res_rev_{cap_tag}').exists()

    # Shared-layer default omission (both keys omitted for (False, 0.05)) stays accepted; partial omission is rejected.
    omitted_src = tmp_path / 'omitted_default_src'
    rep_omitted_src = opt.run_parametric_optimization(
        conds, output_dir=omitted_src,
        variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements=req, method='sobol', n_init=2, n_iter=0,
        allow_low_re_corners=False, max_low_re_heat_share=0.05, workers=1,
    )
    b0_path = omitted_src / rep_omitted_src['history'][0]['directory'] / 'batch.json'
    b0 = json.loads(b0_path.read_text(encoding='utf-8'))
    b0.pop('max_low_re_heat_share', None)
    b0_path.write_text(json.dumps(b0), encoding='utf-8')
    with pytest.raises(ValueError, match='missing max_low_re_heat_share'):
        opt.resume_parametric_optimization(omitted_src / 'optimization.json', output_dir=tmp_path / 'res_partial_omit')
    assert not (tmp_path / 'res_partial_omit').exists()

    b0.pop('allow_low_re_corners', None)
    b0_path.write_text(json.dumps(b0), encoding='utf-8')
    resumed_omitted = opt.resume_parametric_optimization(
        omitted_src / 'optimization.json', output_dir=tmp_path / 'res_omitted', workers=1,
    )
    assert resumed_omitted['status'] == 'completed'
    assert resumed_omitted['max_low_re_heat_share'] == 0.05

    # Consistent intermediate cap (0.25) passes both archive check and repeat.
    mid_src = tmp_path / 'mid_025_src'
    rep_mid = opt.run_parametric_optimization(
        conds, output_dir=mid_src,
        variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements=req, method='sobol', n_init=2, n_iter=0,
        allow_low_re_corners=True, max_low_re_heat_share=0.25, workers=1,
    )
    assert rep_mid['max_low_re_heat_share'] == 0.25
    rep_mid_repeat = opt.repeat_parametric_optimization(
        mid_src / 'optimization-input.json', output_dir=tmp_path / 'mid_025_repeat',
        on_output_created=lambda p: None, workers=1,
    )
    assert rep_mid_repeat['max_low_re_heat_share'] == 0.25


def test_save_case_oserror_stops_study_immediately(tmp_path, monkeypatch, native_control):
    """An OSError during save_case is fatal and stops the parametric study immediately."""
    from tm1.file_io import case_io

    cfg = _air_3d_config(Nx=6, Ny=5, Nz=3)
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 1000.0, 'dP_A_max_Pa': 500000.0, 'dP_B_max_Pa': 500000.0}}
    save_calls = []

    def fail_save_case(case, path):
        save_calls.append(path)
        raise OSError('simulated disk full on save_case')

    monkeypatch.setattr(case_io, 'save_case', fail_save_case)
    out_dir = tmp_path / 'save_err'
    with pytest.raises(OSError, match='simulated disk full on save_case'):
        opt.run_parametric_optimization(
            conds,
            output_dir=out_dir,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            method='sobol',
            n_init=3,
            n_iter=0,
            seed=7,
            control=native_control,
            workers=1,
        )
    assert len(save_calls) == 1  # Stopped on design 0; did not continue to design 1 or 2.
    saved = json.loads((out_dir / 'optimization.json').read_text(encoding='utf-8'))
    assert saved['status'] == 'failed'
    assert saved['stop_reason'] == 'fatal_error'
    assert 'OSError' in saved['reason']
    assert len(saved['history']) == 1 and saved['history'][0]['status'] == 'error'
    assert 'failure_kind' not in saved['history'][0]
    assert saved['n_evaluated'] == 0 and saved['n_failed'] == 0
    assert saved['consecutive_non_analytic_failures'] == 0
    # Resuming from a fatal-error record must be rejected (never silently skipping design 0).
    with pytest.raises(ValueError, match='fatal|error'):
        opt.resume_parametric_optimization(out_dir / 'optimization.json', output_dir=tmp_path / 'save_err_resumed', workers=1)


def test_pause_resume_and_repeat_consistency(tmp_path, monkeypatch):
    """Paused parametric search resumes cleanly into a new directory with identical results."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}

    def metrics_fn(cid, c, ma, mb):
        return {
            'Q_cold': 70000.0 + 15000.0 * c.geometry.L_dom_m,
            'dP_A': 10000.0 + 5000.0 * c.geometry.L_dom_m / c.geometry.H_dom_m,
            'dP_B': 5000.0 + 2000.0 * c.geometry.H_dom_m,
        }

    _patch_fake_compact_batch(
        monkeypatch,
        lambda index, batch_conds, root, resume_saved: _completed_batch_result(batch_conds, metrics_fn),
    )

    # Full uninterrupted reference run.
    ref = opt.run_parametric_optimization(
        conds,
        output_dir=tmp_path / 'ref',
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        method='sobol',
        n_init=2,
        n_iter=2,
        seed=7,
        workers=1,
    )

    # Run with pause after design 2 (iteration 1).
    pause_ev = Event()

    def on_update(state):
        if state['report']['n_evaluated'] == 2:
            pause_ev.set()

    src_dir = tmp_path / 'paused_src'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=src_dir,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            method='sobol',
            n_init=2,
            n_iter=2,
            seed=7,
            workers=1,
            on_update=on_update,
            pause_check=pause_ev.is_set,
        )
    checkpoint_bytes = (src_dir / 'optimization.json').read_bytes()
    resumed = opt.resume_parametric_optimization(
        src_dir / 'optimization.json', output_dir=tmp_path / 'resumed', workers=1,
    )
    assert (src_dir / 'optimization.json').read_bytes() == checkpoint_bytes
    assert resumed['status'] == 'completed'
    assert resumed['initial_designs'] == ref['initial_designs']
    assert [p['x_decisions'] for p in resumed['proposals']] == [p['x_decisions'] for p in ref['proposals']]
    assert resumed['coarse_pareto_indices'] == ref['coarse_pareto_indices']
    assert resumed['hypervolume'] == pytest.approx(ref['hypervolume'], rel=1e-12, abs=1e-12)

    repeated = opt.repeat_parametric_optimization(
        src_dir / 'optimization-input.json',
        output_dir=tmp_path / 'repeated',
        on_output_created=lambda p: None,
        workers=1,
    )
    assert repeated['coarse_pareto_indices'] == ref['coarse_pareto_indices']
    assert [r['x_decision'] for r in repeated['history']] == [r['x_decision'] for r in ref['history']]


def test_live_reports_without_baseline_and_job_format_dispatch(tmp_path, monkeypatch):
    """LiveReports works without baseline and optimization_job enforces exclusive formats."""
    events = []
    (tmp_path / 'job_live').mkdir(exist_ok=True)
    writer = job_mod.LiveReports(tmp_path / 'job_live', lambda kind, data: events.append(data))
    report = {
        'format': 'optimization_parametric_v1',
        'status': 'running',
        'stage': 'initial',
        'n_evaluated': 1,
        'design_budget': 4,
        'n_usable': 0,
        'pareto_indices': [],
        'history': [{'index': 0, 'status': 'failed', 'failure_kind': 'choked_flow', 'reason': 'choked'}],
        'reason': None,
    }
    writer({'report': report, 'conditions': [], 'elapsed_s': 1.2, 'eta_s': 3.6})
    assert len(events) == 1
    Catalog().validate('defs', 'update', events[0])
    assert events[0]['n_failed'] == 1 and events[0]['reasons'] == ['choked']

    # Route dispatch: optimization_job.study, resume, repeat with exclusive formats.
    cfg = _air_3d_config()
    cond_rows = [{
        'condition_id': 'C1',
        'T_in_A_K': 422.0, 'P_in_A_Pa': 192362.0, 'mass_flow_A_kg_s': 0.877528,
        'T_in_B_K': 322.0, 'P_in_B_Pa': 101325.0, 'mass_flow_B_kg_s': 1.211560,
    }]
    args = job_mod.parametric_study_arguments(
        cfg,
        cond_rows,
        {'variables': ['L_dom_m', 'H_dom_m'], 'bounds': [[0.7, 1.3], [0.35, 0.65]], 'port_template': 'full_open'},
        {'objective_mode': 'pareto_q_dp', 'conditions': {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}},
        'sobol', 2, 1, 1, 7,
    )
    args['output_dir'] = str(tmp_path / 'job_study')
    args['workers'] = 1
    Catalog().validate('optimization.study', 'args', args)

    # Mixing field_spec with parametric_space fails both schema and handler.
    with pytest.raises(ProtocolError):
        Catalog().validate('optimization.study', 'args', dict(args, field_spec={}))

    _patch_fake_compact_batch(
        monkeypatch,
        lambda index, batch_conds, root, resume_saved: _completed_batch_result(
            batch_conds, lambda cid, c, ma, mb: {'Q_cold': 80000.0, 'dP_A': 12000.0, 'dP_B': 6000.0},
        ),
    )

    class _Ctx:
        cli = True
        job_directory = None
        control = RunControl()
        output_directory = None
        cause = None

        @staticmethod
        def pause_check():
            return False

        @staticmethod
        def emit(kind, data):
            pass

    ctx = _Ctx()
    out = job_mod.study(deepcopy(args), ctx)
    assert out['state'] == 'completed', out
    assert Path(out['outputs']['report']).is_file()
    rep_ctx = _Ctx()
    rep_out = job_mod.repeat(
        {'input_file': out['outputs']['input'], 'output_dir': str(tmp_path / 'job_repeat'), 'workers': 1},
        rep_ctx,
    )
    assert rep_out['state'] == 'completed', rep_out
    res_ctx = _Ctx()
    res_out = job_mod.resume(
        {'checkpoint_file': out['outputs']['report'], 'output_dir': str(tmp_path / 'job_resume'), 'workers': 1},
        res_ctx,
    )
    assert res_out['state'] == 'completed', res_out


def test_propose_parametric_bo_qlognei_and_unbounded_q_ref_and_bo_resume(tmp_path, monkeypatch):
    """Real BoTorch qLogNEI (min_mass/min_volume), unbounded Q_min_W, and BO pause/resume parity."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]

    def metrics_fn(cid, c, ma, mb):
        return {
            'Q_cold': 65000.0 + 20000.0 * c.geometry.L_dom_m,
            'dP_A': 12000.0 + 4000.0 * c.geometry.L_dom_m / c.geometry.H_dom_m,
            'dP_B': 6000.0 + 1500.0 * c.geometry.H_dom_m,
        }

    _patch_fake_compact_batch(
        monkeypatch,
        lambda index, batch_conds, root, resume_saved: _completed_batch_result(batch_conds, metrics_fn),
    )

    # 1. Real qLogNEI min_mass & min_volume.
    for mode in ('min_mass', 'min_volume'):
        res = opt.run_parametric_optimization(
            conds,
            output_dir=tmp_path / f'bo_{mode}',
            variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
            bounds=((0.7, 1.3), (0.35, 0.65), (0.35, 0.65)),
            parametric_requirements={
                'objective_mode': mode,
                'conditions': {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}},
            },
            method='qlognei',
            n_init=3,
            n_iter=1,
            seed=7,
            workers=1,
        )
        assert res['status'] == 'completed' and len(res['proposals']) == 1
        assert res['ref_point'] is None and res['hypervolume_status'] == 'not_applicable'

    # 2. Pure exploration mode (no Q_min_W, default ref [0.0, -1.05] and custom Q_ref_W).
    res_open = opt.run_parametric_optimization(
        conds,
        output_dir=tmp_path / 'bo_open_q',
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements={
            'objective_mode': 'pareto_q_dp',
            'Q_ref_W': 50000.0,
            'conditions': {'C1': {'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}},
        },
        method='qlognehvi',
        n_init=3,
        n_iter=1,
        seed=7,
        workers=1,
    )
    assert res_open['status'] == 'completed'
    assert res_open['ref_point'] == [50000.0, -1.05]
    assert res_open['hypervolume_status'] == 'available' and res_open['hypervolume'] > 0.0

    # 3. Real BO pause after iteration 1 -> resume -> exact parity with uninterrupted run.
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    bo_ref = opt.run_parametric_optimization(
        conds,
        output_dir=tmp_path / 'bo_ref',
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        method='qlognehvi',
        n_init=3,
        n_iter=2,
        seed=7,
        workers=1,
    )
    pause_ev = Event()

    def pause_after_iter1(state):
        if state['report']['n_evaluated'] == 4:
            pause_ev.set()

    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=tmp_path / 'bo_paused',
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            method='qlognehvi',
            n_init=3,
            n_iter=2,
            seed=7,
            workers=1,
            on_update=pause_after_iter1,
            pause_check=pause_ev.is_set,
        )
    bo_resumed = opt.resume_parametric_optimization(
        tmp_path / 'bo_paused/optimization.json', output_dir=tmp_path / 'bo_resumed', workers=1,
    )
    assert bo_resumed['status'] == 'completed'
    assert [p['x_decisions'] for p in bo_resumed['proposals']] == [p['x_decisions'] for p in bo_ref['proposals']]
    assert bo_resumed['hypervolume'] == pytest.approx(bo_ref['hypervolume'], rel=1e-12, abs=1e-12)


def test_fixed_small_grid_parametric_v1_real_3d_regression(tmp_path):
    """Fixed small-grid 3D regression test for optimization_parametric_v1 with real native solves."""
    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 40000.0, 'dP_A_max_Pa': 50000.0, 'dP_B_max_Pa': 30000.0}}
    out_dir = tmp_path / 'small_3d_sobol'
    control = RunControl(cpu_threads=1)
    report = opt.run_parametric_optimization(
        conds,
        output_dir=out_dir,
        variables=('L_dom_m', 'H_dom_m', 'Lz_m'),
        bounds=((0.8, 1.2), (0.4, 0.6), (0.4, 0.6)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
        port_template='full_open',
        arrangement='cross',
        method='sobol',
        n_init=2,
        n_iter=1,
        seed=7,
        control=control,
        workers=1,
    )
    assert report['format'] == 'optimization_parametric_v1'
    assert report['status'] == 'completed'
    assert report['n_evaluated'] == 3 and report['n_usable'] == 3 and report['n_feasible'] == 3
    assert report['coarse_pareto_indices']
    assert report['formal_coarse_pareto_indices'] == report['coarse_pareto_indices']
    assert report['verification_coverage'] == 'none'
    assert report['recommendation_track'] == 'not_final_checked'
    assert report['hypervolume_status'] == 'available' and report['hypervolume'] > 0.0
    assert 'baseline' not in report and report['baseline_batches'] == 0
    # Independently recompute U, R, feasibility, Pareto front, and hypervolume from saved batch.json raw quantities.
    indep_y = []
    indep_feas = []
    for row in report['history']:
        batch_dir = out_dir / row['directory']
        batch_doc = json.loads((batch_dir / 'batch.json').read_text(encoding='utf-8'))
        cond_row = batch_doc['conditions'][0]
        metrics_doc = json.loads((batch_dir / cond_row['metrics_file']).read_text(encoding='utf-8'))
        q_cold = -float(metrics_doc['metrics']['Q_B']['value'])
        dp_a = float(metrics_doc['metrics']['dP_A']['value'])
        dp_b = float(metrics_doc['metrics']['dP_B']['value'])
        u_ind = q_cold / limits['C1']['Q_min_W']
        r_ind = max(dp_a / limits['C1']['dP_A_max_Pa'], dp_b / limits['C1']['dP_B_max_Pa'])
        assert row['objectives']['U'] == pytest.approx(u_ind, rel=1e-12, abs=1e-12)
        assert row['objectives']['R'] == pytest.approx(r_ind, rel=1e-12, abs=1e-12)
        assert row['feasible'] == (u_ind >= 1.0 and r_ind <= 1.0)
        indep_y.append([u_ind, -r_ind])
        indep_feas.append(bool(u_ind >= 1.0 and r_ind <= 1.0))
        run_dir = batch_dir / 'condition_001' / 'run'
        assert not (run_dir / 'checkpoint.h5').exists()
        run_rec = json.loads((run_dir / 'run.json').read_text(encoding='utf-8'))
        assert run_rec['checkpoint_interval_s'] is None and run_rec['checkpoint_count'] == 0
    # Independent 2D pairwise non-dominance and vertical-strip hypervolume against [0.95, -1.05].
    indep_front = [
        i for i in range(len(indep_y))
        if indep_feas[i] and not any(
            indep_feas[j] and indep_y[j][0] >= indep_y[i][0] and indep_y[j][1] >= indep_y[i][1]
            and (indep_y[j][0] > indep_y[i][0] or indep_y[j][1] > indep_y[i][1])
            for j in range(len(indep_y)) if j != i
        )
    ]
    assert report['coarse_pareto_indices'] == indep_front
    ref_x, ref_y = 0.95, -1.05
    front_pts = sorted((indep_y[i] for i in indep_front if indep_y[i][0] > ref_x and indep_y[i][1] > ref_y), key=lambda p: p[0])
    indep_hv = 0.0
    prev_x = ref_x
    for idx_p, (px, _) in enumerate(front_pts):
        max_y = max(p[1] for p in front_pts[idx_p:])
        indep_hv += (px - prev_x) * (max_y - ref_y)
        prev_x = px
    assert report['hypervolume'] == pytest.approx(indep_hv, rel=1e-12, abs=1e-12)
    assert report['formal_hypervolume'] == pytest.approx(indep_hv, rel=1e-12, abs=1e-12)
    assert report['exploration_hypervolume'] == pytest.approx(0.0, abs=1e-12)

    # Verify repeat on the same fixed small grid reproduces identical scalar metrics.
    rep_dir = tmp_path / 'small_3d_repeat'
    repeated = opt.repeat_parametric_optimization(
        out_dir / 'optimization-input.json',
        output_dir=rep_dir,
        on_output_created=lambda p: None,
        control=control,
        workers=1,
    )
    assert repeated['coarse_pareto_indices'] == report['coarse_pareto_indices']
    for a, b in zip(report['history'], repeated['history'], strict=True):
        assert a['x_decision'] == b['x_decision']
        assert a['objectives'] == b['objectives']


def test_dedupe_unit_pool_ckdtree_exact_greedy_parity():
    """cKDTree pool deduplication matches exact sequential greedy L-infinity semantics."""
    tol = 2.0 ** -20
    # Chain: 0 keeps, 1 drops (d(0,1)=tol), 2 keeps (d(0,2)=2*tol > tol even though d(1,2)=tol).
    chain = np.array([
        [0.25, 0.25, 0.25],
        [0.25 + tol, 0.25, 0.25],
        [0.25 + 2.0 * tol, 0.25, 0.25],
        [0.25 + 0.5 * tol, 0.25 - 0.5 * tol, 0.25],
        [0.50, 0.50, 0.50],
        [0.50, 0.50, 0.50],
    ], dtype=np.float64)
    rng = np.random.default_rng(123)
    base = rng.random((400, 5))
    dups = base[:80] + rng.uniform(-1.2 * tol, 1.2 * tol, size=(80, 5))
    pool = np.vstack([base, dups, base[:20]])

    def _naive_greedy(arr: np.ndarray, t: float) -> np.ndarray:
        keep = np.zeros(arr.shape[0], dtype=bool)
        kept = []
        for idx in range(arr.shape[0]):
            if not kept or float(np.min(np.max(np.abs(np.asarray(kept) - arr[idx]), axis=1))) > t:
                keep[idx] = True
                kept.append(arr[idx])
        return keep

    assert np.array_equal(opt._dedupe_unit_pool(chain, tol), _naive_greedy(chain, tol))
    assert opt._dedupe_unit_pool(chain, tol).tolist() == [True, False, True, False, True, False]
    assert np.array_equal(opt._dedupe_unit_pool(pool, tol), _naive_greedy(pool, tol))
    assert np.array_equal(opt._dedupe_unit_pool(chain, 0.0), _naive_greedy(chain, 0.0))


def test_mid_solve_checkpoint_option_b1_contracts(tmp_path, monkeypatch):
    """Option B1 disables mid-solve checkpoints for parametric coarse batches only, preserving pause/cancel/restart."""
    from tm1.applications.execution import recovery
    from tm1.applications.optimization import multi_condition
    from tm1.data_types.field_result import FieldResult
    from tm1.preprocess.api import prepare_fixed_mass_flow_case
    from tm1.run_control.cancellation import CancelledError

    fake_lib = tmp_path / 'fake_solver.pyd'
    fake_lib.write_bytes(b'fake-solver-binary')
    cfg = _air_3d_config(Nx=8, Ny=6, Nz=4, df_mode='cfd_smooth')
    case = prepare_fixed_mass_flow_case(cfg, mass_flow_A_kg_s=0.877528, mass_flow_B_kg_s=1.211560, case_id='b1-case')

    seen_calls: list[dict] = []

    def fake_run_case(c, control, *, resume_state=None, checkpoint=None, checkpoint_due=None):
        control.check_cancelled()
        seen_calls.append({
            'resume_state': resume_state,
            'has_checkpoint': checkpoint is not None,
            'has_due': checkpoint_due is not None,
            'has_cancel': control.cancel_check is not None,
        })
        return FieldResult(
            result_id='res-b1',
            case_id=c.case_id,
            backend_id='cpp',
            backend_version='full_3d_v5',
            grid=c.grid,
            fields={'Ta': np.full((8, 6, 4), 350.0)},
            field_metadata={'Ta': {'unit': 'K', 'state': 'cell', 'axes': ('x', 'y', 'z'), 'location': 'cell'}},
            model_refs=c.model_refs,
            boundary_fluxes={},
            pressure_evidence={},
            run_status={'execution': 'completed', 'converged': True, 'outer_index': 1},
            metadata={'dimension': 3, 'thermal_mode': 'model_h', 'design_mode': 'uniform', 'parameters': c.parameters, 'design_fields': c.design_fields},
        )

    def fake_eval(field):
        return _make_summary(cfg, Q_cold=80000.0, dP_A=12000.0, dP_B=6000.0)['performance']

    monkeypatch.setattr(recovery, 'run_case', fake_run_case)

    ctrl = RunControl(backend='cpp', native_library=str(fake_lib))
    # 1. Default mid_solve_checkpoint=True keeps checkpoint callbacks active.
    _, res_default, _ = recovery.compute_prepared_run(
        case, tmp_path / 'run_default', checkpoint_interval_s=60.0, control=ctrl, evaluate=fake_eval,
    )
    assert seen_calls[-1]['has_checkpoint'] is True and seen_calls[-1]['has_due'] is True
    assert res_default.metadata['recovery']['checkpoint_interval_s'] == 60.0

    # 2. mid_solve_checkpoint=False passes checkpoint=None and checkpoint_due=None, omits checkpoint.h5, keeps cancel_check.
    _, res_b1, _ = recovery.compute_prepared_run(
        case, tmp_path / 'run_b1', checkpoint_interval_s=60.0, control=replace(ctrl, cancel_check=lambda: False),
        evaluate=fake_eval, mid_solve_checkpoint=False,
    )
    assert seen_calls[-1] == {'resume_state': None, 'has_checkpoint': False, 'has_due': False, 'has_cancel': True}
    assert not (tmp_path / 'run_b1' / 'checkpoint.h5').exists()
    run_rec = json.loads((tmp_path / 'run_b1' / 'run.json').read_text(encoding='utf-8'))
    assert run_rec['checkpoint_interval_s'] is None and run_rec['checkpoint_count'] == 0 and run_rec['checkpoint_seconds'] == 0.0
    assert res_b1.metadata['recovery']['checkpoint_file'] is None and res_b1.metadata['recovery']['checkpoint_interval_s'] is None

    # 3. Immediate cancellation propagates even with mid_solve_checkpoint=False.
    with pytest.raises(CancelledError):
        recovery.compute_prepared_run(
            case, tmp_path / 'run_cancel', checkpoint_interval_s=60.0,
            control=replace(ctrl, cancel_check=lambda: True), evaluate=fake_eval, mid_solve_checkpoint=False,
        )

    # 4. Pause before solve with mid_solve_checkpoint=False raises PausedRun cleanly.
    with pytest.raises(PausedRun):
        recovery.compute_prepared_run(
            case, tmp_path / 'run_pause', checkpoint_interval_s=60.0,
            control=ctrl, pause_check=lambda: True, evaluate=fake_eval, mid_solve_checkpoint=False,
        )

    # 5. Invalid non-bool mid_solve_checkpoint is rejected.
    with pytest.raises(ValueError, match='mid_solve_checkpoint'):
        recovery.compute_prepared_run(
            case, tmp_path / 'run_bad', checkpoint_interval_s=60.0, control=ctrl, mid_solve_checkpoint=0,
        )
    with pytest.raises(ValueError, match='mid_solve_checkpoint'):
        multi_condition.evaluate_compact_condition_batch(
            [('C1', cfg, 0.877528, 1.211560)], output_dir=tmp_path / 'batch_bad',
            control=ctrl, workers=1, mid_solve_checkpoint=0,
        )

    # 6. Parametric optimizer always passes mid_solve_checkpoint=False automatically (no user/schema setting).
    captured_flags: list[bool] = []

    def spy_eval(*args, **kwargs):
        captured_flags.append(kwargs.get('mid_solve_checkpoint'))
        return _completed_batch_result(
            args[0], lambda cid, c, ma, mb: {'Q_cold': 80000.0, 'dP_A': 12000.0, 'dP_B': 6000.0},
        )

    monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', spy_eval)
    opt.run_parametric_optimization(
        [('C1', cfg, 0.877528, 1.211560)],
        output_dir=tmp_path / 'param_b1',
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}},
        method='sobol',
        n_init=1,
        n_iter=0,
        seed=7,
        workers=1,
    )
    assert captured_flags == [False]


def test_h1_design_drag_sources_per_design_and_intra_design_condition_differences(tmp_path, monkeypatch):
    """H1: design drag_sources reflect that design's own conditions, never leaking design 0 across designs."""
    cfg = _air_3d_config(df_mode='experimental')
    conds = [
        ('C1', cfg, 0.877528, 1.211560),
        ('C2', replace(cfg, fluid_A=replace(cfg.fluid_A, T_in_K=400.0)), 0.70, 0.95),
    ]
    limits = {
        'C1': {'Q_min_W': 40000.0, 'dP_A_max_Pa': 40000.0, 'dP_B_max_Pa': 30000.0},
        'C2': {'Q_min_W': 35000.0, 'dP_A_max_Pa': 40000.0, 'dP_B_max_Pa': 30000.0},
    }

    def handler(index, batch_conds, root, resume_saved):
        def mfn(cid, c, ma, mb):
            # Design 0: 7/0.6 with scale_F=2.847519; Design 1: 6/0.4 with scale_F=3.708739 + transfer;
            # Design 1 also has condition-specific B.extrapolated (True on C1, False on C2).
            if index == 0:
                ds = {
                    'A': {'mode': 'experimental', 'campaign': 'shanghai-exp-v1', 'scope': 'exp-g7',
                          'scale_F': 2.847519, 'extrapolated': False},
                    'B': {'mode': 'experimental', 'campaign': 'shanghai-exp-v1', 'scope': 'exp-g7',
                          'scale_F': 2.847519, 'extrapolated': False},
                }
            else:
                ds = {
                    'A': {'mode': 'experimental', 'campaign': 'shanghai-exp-v1', 'scope': 'exp-g7',
                          'scale_F': 3.708739, 'transfer_note': 'ASSUMP-AIR-SF-GEOM-TRANSFER',
                          'extrapolated': False},
                    'B': {'mode': 'experimental', 'campaign': 'shanghai-exp-v1', 'scope': 'exp-g7',
                          'scale_F': 3.708739, 'transfer_note': 'ASSUMP-AIR-SF-GEOM-TRANSFER',
                          'extrapolated': (cid == 'C1')},
                }
            return {
                'Q_cold': 60000.0 + 5000.0 * index,
                'dP_A': 12000.0,
                'dP_B': 8000.0,
                'formal': False,
                'exploration': True,
                'drag_sources': ds,
            }
        return _completed_batch_result(batch_conds, mfn, formal=False, exploration=True)

    _patch_fake_compact_batch(monkeypatch, handler)
    pause_ev = Event()

    def pause_after_first(state):
        if state['report']['n_evaluated'] == 1:
            pause_ev.set()

    out_paused = tmp_path / 'h1_paused'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=out_paused,
            variables=('L_cell_mm', 't_wall_mm'),
            bounds=((5.0, 8.0), (0.4, 0.6)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=7,
            allow_calibration_transfer=True,
            allow_df_speed_admission=True,
            workers=1,
            on_update=pause_after_first,
            pause_check=pause_ev.is_set,
        )
    resumed = opt.resume_parametric_optimization(
        out_paused / 'optimization.json', output_dir=tmp_path / 'h1_resumed', workers=1,
    )
    assert resumed['status'] == 'completed'
    d0, d1 = resumed['history'][0], resumed['history'][1]
    assert d0['drag_sources']['A']['scale_F'] == pytest.approx(2.847519)
    assert 'transfer_note' not in d0['drag_sources']['A']
    assert d1['drag_sources']['A']['scale_F'] == pytest.approx(3.708739)
    assert d1['drag_sources']['A']['transfer_note'] == 'ASSUMP-AIR-SF-GEOM-TRANSFER'
    # Condition-specific extrapolated flag differs between C1 (True) and C2 (False) on design 1 side B:
    # per-condition records retain their own values, while design summary omits the conflicting flag.
    assert d1['condition_eligibility']['C1']['drag_sources']['B']['extrapolated'] is True
    assert d1['condition_eligibility']['C2']['drag_sources']['B']['extrapolated'] is False
    assert 'extrapolated' not in d1['drag_sources']['B']


def test_h2_mixed_formal_exploration_qualification_and_per_track_hv(tmp_path, monkeypatch):
    """H2: mixed formal + approved-exploration conditions classify as exploration, with independent per-track HV."""
    cfg = _air_3d_config()
    conds = [
        ('C1', cfg, 0.877528, 1.211560),
        ('C2', replace(cfg, fluid_A=replace(cfg.fluid_A, T_in_K=400.0)), 0.70, 0.95),
    ]
    limits = {
        'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 20000.0, 'dP_B_max_Pa': 20000.0},
        'C2': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 20000.0, 'dP_B_max_Pa': 20000.0},
    }

    # Design 0: all formal (U=1.2, R=0.7) -> formal track
    # Design 1: mixed (C1 formal, C2 approved low-Re exploration) (U=1.5, R=0.5) -> dominates design 0 on overall,
    #           must belong to exploration track while design 0 stays on formal_coarse_pareto_indices!
    # Design 2: all exploration (U=1.3, R=0.4) -> non-dominated on exploration track alongside design 1
    # Design 3: unapproved reject on C2 (U=2.0, R=0.2) -> neither formal nor exploration!
    def handler(index, batch_conds, root, resume_saved):
        def mfn(cid, c, ma, mb):
            if index == 0:
                return {'Q_cold': 60000.0, 'dP_A': 14000.0, 'dP_B': 10000.0, 'formal': True, 'exploration': False}
            if index == 1:
                is_c1 = (cid == 'C1')
                return {
                    'Q_cold': 75000.0, 'dP_A': 10000.0, 'dP_B': 9000.0,
                    'formal': is_c1, 'exploration': not is_c1,
                }
            if index == 2:
                return {'Q_cold': 65000.0, 'dP_A': 8000.0, 'dP_B': 7000.0, 'formal': False, 'exploration': True}
            return {
                'Q_cold': 100000.0, 'dP_A': 4000.0, 'dP_B': 4000.0,
                'formal': False, 'exploration': False, 'research_admitted': False,
                'unapproved_rejects': ['unapproved_extrapolation:nu_re'],
            }
        return _completed_batch_result(batch_conds, mfn)

    _patch_fake_compact_batch(monkeypatch, handler)
    pause_ev = Event()

    def pause_mid(state):
        if state['report']['n_evaluated'] == 2:
            pause_ev.set()

    src_dir = tmp_path / 'h2_src'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=src_dir,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            method='sobol',
            n_init=4,
            n_iter=0,
            seed=7,
            allow_low_re_corners=True,
            workers=1,
            on_update=pause_mid,
            pause_check=pause_ev.is_set,
        )
    report = opt.resume_parametric_optimization(src_dir / 'optimization.json', output_dir=tmp_path / 'h2_res', workers=1)
    assert report['n_feasible'] == 4
    assert [r['coarse_formal_eligible'] for r in report['history']] == [True, False, False, False]
    assert [r['coarse_exploration_eligible'] for r in report['history']] == [False, True, True, False]
    assert report['n_coarse_formal'] == 1 and report['n_coarse_exploration'] == 2
    assert report['coarse_pareto_indices'] == [3]  # Overall feasible front dominated by design 3
    assert report['formal_coarse_pareto_indices'] == [0]  # Preserved independently of cross-track dominance!
    assert report['exploration_coarse_pareto_indices'] == [1, 2]
    # Independent per-track HVs on frozen ref=[0.95, -1.05]:
    # Formal [0]: (1.2 - 0.95) * (-0.7 - (-1.05)) = 0.25 * 0.35 = 0.0875
    assert report['formal_hypervolume'] == pytest.approx(0.0875, rel=1e-12, abs=1e-12)
    # Exploration [1=(1.5,-0.5), 2=(1.3,-0.4)]:
    # (1.3 - 0.95)*(-0.4 - (-1.05)) + (1.5 - 1.3)*(-0.5 - (-1.05)) = 0.35*0.65 + 0.20*0.55 = 0.2275 + 0.11 = 0.3375
    assert report['exploration_hypervolume'] == pytest.approx(0.3375, rel=1e-12, abs=1e-12)
    assert len(report['formal_hypervolume_history']) == 4
    assert len(report['exploration_hypervolume_history']) == 4
    assert report['formal_hypervolume_history'][-1] == pytest.approx(0.0875)
    assert report['exploration_hypervolume_history'][-1] == pytest.approx(0.3375)


def test_h3_resume_rejects_tampered_pending_bo_proposals_and_no_clip_fallback(tmp_path, monkeypatch):
    """H3: tampered pending BO proposals violating analytic caps, dedupe, or failure radius fail before evaluation."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')
    cfg = _air_3d_config(Lz_m=0.5)
    conds = [('C1', cfg, 0.877528, 1.211560)]
    v_cap = 0.26  # [1.3, 0.65] -> 1.3*0.65*0.5 = 0.4225 > 0.26
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}

    def handler(index, batch_conds, root, resume_saved):
        if index == 2:
            return _failed_batch_result(batch_conds, failure_kind='not_converged', reason='simulated fail')
        return _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {'Q_cold': 72000.0 + 5000.0 * c.geometry.L_dom_m, 'dP_A': 12000.0, 'dP_B': 8000.0},
        )

    calls = _patch_fake_compact_batch(monkeypatch, handler)
    pause_ev = Event()

    def pause_after_proposal(state):
        if len(state['report']['proposals']) == 1 and len(state['report']['history']) == 3:
            pause_ev.set()

    src_dir = tmp_path / 'h3_src'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=src_dir,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'V_max_m3': v_cap, 'conditions': limits},
            method='qlognehvi',
            n_init=3,
            n_iter=1,
            seed=7,
            workers=1,
            on_update=pause_after_proposal,
            pause_check=pause_ev.is_set,
        )
    saved_doc = json.loads((src_dir / 'optimization.json').read_text(encoding='utf-8'))
    # Simulate pause right after proposal persistence before history[3] is created (line 1883).
    if len(saved_doc['history']) == 4:
        assert saved_doc['history'][3]['status'] in ('running', 'paused')
        saved_doc['history'] = saved_doc['history'][:3]
        (src_dir / 'optimization.json').write_text(json.dumps(saved_doc, indent=2) + '\n', encoding='utf-8')
    assert len(saved_doc['proposals']) == 1 and len(saved_doc['history']) == 3

    # Normal mid-proposal resume succeeds.
    normal_res = opt.resume_parametric_optimization(src_dir / 'optimization.json', output_dir=tmp_path / 'h3_ok', workers=1)
    assert normal_res['status'] == 'completed' and normal_res['n_evaluated'] == 4

    # 1. Analytic violation ([1.3, 0.65] -> V=0.4225 > 0.26).
    # 2. Duplicate of initial design 0.
    # 3. Within failure exclusion radius (0.02) of failed initial design 2.
    init0 = saved_doc['initial_designs'][0]
    fail2 = saved_doc['initial_designs'][2]
    near_fail2 = [fail2[0] + 0.005 * (1.3 - 0.7), fail2[1]]
    for tag, bad_x in (
        ('analytic', [1.3, 0.65]),
        ('dup_init', init0),
        ('fail_rad', near_fail2),
    ):
        tampered = deepcopy(saved_doc)
        tampered['proposals'][0]['x_decisions'] = [bad_x]
        bad_dir = tmp_path / f'h3_bad_{tag}'
        bad_dir.mkdir()
        (bad_dir / 'optimization-input.json').write_text((src_dir / 'optimization-input.json').read_text(encoding='utf-8'), encoding='utf-8')
        (bad_dir / 'optimization.json').write_text(json.dumps(tampered, indent=2) + '\n', encoding='utf-8')
        for i in range(3):
            d_src = src_dir / f'design_{i:04d}'
            d_dst = bad_dir / f'design_{i:04d}'
            d_dst.mkdir()
            (d_dst / 'batch.json').write_text((d_src / 'batch.json').read_text(encoding='utf-8'), encoding='utf-8')
            (d_dst / 'batch-input.json').write_text((d_src / 'batch-input.json').read_text(encoding='utf-8'), encoding='utf-8')
        before_calls = len(calls)
        with pytest.raises(ValueError):
            opt.resume_parametric_optimization(bad_dir / 'optimization.json', output_dir=tmp_path / f'h3_out_{tag}', workers=1)
        assert len(calls) == before_calls  # Rejected before any batch evaluation!

    # 4. _propose_parametric_bo must raise (not clip) if discrete optimizer returns an off-pool point.
    import torch
    from botorch import optim as botorch_optim
    space = build_parametric_space(
        conds, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        port_template='full_open', arrangement='cross',
    )
    req = validate_parametric_requirements({'objective_mode': 'pareto_q_dp', 'conditions': limits}, ('C1',))
    X_tr = np.array([[0.8, 0.4], [1.1, 0.55]], dtype=np.float64)
    Y_tr = np.array([[1.1, -0.7], [1.2, -0.6]], dtype=np.float64)
    monkeypatch.setattr(
        botorch_optim,
        'optimize_acqf_discrete',
        lambda acqf, q, choices, **kw: (torch.tensor([[0.123456789, 0.987654321]], dtype=torch.double), torch.tensor([0.5], dtype=torch.double)),
    )
    with pytest.raises(ValueError, match='screened candidate pool'):
        opt._propose_parametric_bo(
            space, X_tr, Y_tr, req, [0.95, -1.05],
            method='qlognehvi', q_batch=1, seed=7, evaluated_X=X_tr, failed_X=np.empty((0, 2)),
            anchors_X=X_tr, pool_global=64, pool_local=0, pool_max_global=128,
        )


def test_h4_resume_rejects_tampered_verification_recommendation_and_params(tmp_path, monkeypatch):
    """H4: tampered verification_coverage, recommendation_track, recommended_indices, or params fail before publish."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    _patch_fake_compact_batch(
        monkeypatch,
        lambda idx, bc, root, rs: _completed_batch_result(
            bc, lambda cid, c, ma, mb: {'Q_cold': 75000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
        ),
    )
    pause_ev = Event()

    def pause_after_first(state):
        if state['report']['n_evaluated'] == 1:
            pause_ev.set()

    src_dir = tmp_path / 'h4_src'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=src_dir,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=7,
            workers=1,
            on_update=pause_after_first,
            pause_check=pause_ev.is_set,
        )
    base_doc = json.loads((src_dir / 'optimization.json').read_text(encoding='utf-8'))

    # Normal resume: live and saved reports both keep coarse-only contract.
    live_reports = []
    ok_res = opt.resume_parametric_optimization(
        src_dir / 'optimization.json', output_dir=tmp_path / 'h4_ok', workers=1,
        on_update=lambda s: live_reports.append(s['report']),
    )
    assert live_reports
    for rep in [*live_reports, ok_res]:
        assert rep['verification_coverage'] == 'none'
        assert rep['recommendation_track'] == 'not_final_checked'
        assert rep['recommended_indices'] == []
        assert rep['verified_pareto_indices'] == []

    # Tampering checks: every case rejected before output creation or first live publish.
    tamper_cases = [
        ('ver_cov', lambda d: d.__setitem__('verification_coverage', 'complete')),
        ('rec_track', lambda d: d.__setitem__('recommendation_track', 'formal')),
        ('rec_idx', lambda d: d.__setitem__('recommended_indices', [0])),
        ('bad_params', lambda d: d['history'][0]['params'].__setitem__('L_dom_m', 999.0)),
    ]
    for tag, mutator in tamper_cases:
        bad_doc = deepcopy(base_doc)
        mutator(bad_doc)
        bad_dir = tmp_path / f'h4_bad_{tag}'
        bad_dir.mkdir()
        (bad_dir / 'optimization-input.json').write_text((src_dir / 'optimization-input.json').read_text(encoding='utf-8'), encoding='utf-8')
        (bad_dir / 'optimization.json').write_text(json.dumps(bad_doc, indent=2) + '\n', encoding='utf-8')
        (bad_dir / 'design_0000').mkdir()
        (bad_dir / 'design_0000/batch.json').write_text((src_dir / 'design_0000/batch.json').read_text(encoding='utf-8'), encoding='utf-8')
        (bad_dir / 'design_0000/batch-input.json').write_text((src_dir / 'design_0000/batch-input.json').read_text(encoding='utf-8'), encoding='utf-8')
        live_seen = []
        with pytest.raises(ValueError):
            opt.resume_parametric_optimization(
                bad_dir / 'optimization.json', output_dir=tmp_path / f'h4_out_{tag}', workers=1,
                on_update=lambda s: live_seen.append(s),
            )
        assert not live_seen


def test_h5_corrupted_completed_row_not_skipped_and_failed_row_batch_verified(tmp_path, monkeypatch):
    """H5: retained-evidence error keeps completed row uncorrupted; resume verifies failed-row batch.json."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}

    def handler_initial(index, batch_conds, root, resume_saved):
        if index == 0:
            return _failed_batch_result(batch_conds, failure_kind='not_converged', reason='physical fail')
        return _completed_batch_result(
            batch_conds, lambda cid, c, ma, mb: {'Q_cold': 75000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
        )

    calls = _patch_fake_compact_batch(monkeypatch, handler_initial)
    pause_ev = Event()

    def pause_at_two(state):
        if state['report']['n_evaluated'] == 2:
            pause_ev.set()

    src_dir = tmp_path / 'h5_src'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=src_dir,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            method='sobol',
            n_init=3,
            n_iter=0,
            seed=7,
            workers=1,
            on_update=pause_at_two,
            pause_check=pause_ev.is_set,
        )

    # 1. Valid resume skips true physical failed design 0 without retrying it.
    before = len(calls)
    res_ok = opt.resume_parametric_optimization(src_dir / 'optimization.json', output_dir=tmp_path / 'h5_ok', workers=1)
    assert res_ok['status'] == 'completed' and res_ok['n_failed'] == 1 and res_ok['n_usable'] == 2
    assert len(calls) - before == 2  # Verified design 1 + evaluated design 2; design 0 not retried.

    # 2. Removing batch.json for failed design 0 makes resume reject the unverified failed row.
    bad_fail_dir = tmp_path / 'h5_bad_fail'
    bad_fail_dir.mkdir()
    (bad_fail_dir / 'optimization-input.json').write_text((src_dir / 'optimization-input.json').read_text(encoding='utf-8'), encoding='utf-8')
    (bad_fail_dir / 'optimization.json').write_text((src_dir / 'optimization.json').read_text(encoding='utf-8'), encoding='utf-8')
    with pytest.raises(ValueError, match='batch'):
        opt.resume_parametric_optimization(bad_fail_dir / 'optimization.json', output_dir=tmp_path / 'h5_bad_fail_out', workers=1)

    # 3. Corrupted retained completed row on resume raises ValueError and does NOT turn row 1 into skippable 'failed'.
    def handler_corrupt(index, batch_conds, root, resume_saved):
        if index == 1:
            return _completed_batch_result(
                batch_conds, lambda cid, c, ma, mb: {'Q_cold': 99999.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            )
        return _completed_batch_result(
            batch_conds, lambda cid, c, ma, mb: {'Q_cold': 75000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
        )

    _patch_fake_compact_batch(monkeypatch, handler_corrupt)
    corrupt_out = tmp_path / 'h5_corrupt_out'
    with pytest.raises(ValueError, match='objectives differ'):
        opt.resume_parametric_optimization(src_dir / 'optimization.json', output_dir=corrupt_out, workers=1)
    saved_corrupt = json.loads((corrupt_out / 'optimization.json').read_text(encoding='utf-8'))
    assert saved_corrupt['stop_reason'] == 'fatal_error'
    assert saved_corrupt['history'][1]['status'] != 'failed'
    with pytest.raises(ValueError, match='fatal|error'):
        opt.resume_parametric_optimization(corrupt_out / 'optimization.json', output_dir=tmp_path / 'h5_corrupt_retry', workers=1)


def test_h6_locked_failure_radius_and_k_fail_stop_on_public_and_saved_paths(tmp_path, monkeypatch):
    """H6: failure_exclusion_radius=0.02 and K_fail_stop=5 are locked on protocol, job, API, and resume/repeat."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    space_doc = {
        'variables': ['L_dom_m', 'H_dom_m'],
        'bounds': [[0.7, 1.3], [0.35, 0.65]],
        'port_template': 'full_open',
        'arrangement': 'cross',
    }
    req_doc = {'objective_mode': 'pareto_q_dp', 'conditions': limits}
    cond_rows = [{
        'condition_id': 'C1', 'T_in_A_K': 422.0, 'P_in_A_Pa': 192362.0, 'mass_flow_A_kg_s': 0.877528,
        'T_in_B_K': 322.0, 'P_in_B_Pa': 101325.0, 'mass_flow_B_kg_s': 1.211560,
    }]

    # 1. Protocol catalog rejects both overrides.
    catalog = Catalog()
    base_args = {
        'format': 'optimization_parametric_v1',
        'config': cfg.to_dict(),
        'conditions': cond_rows,
        'parametric_space': space_doc,
        'parametric_requirements': req_doc,
        'method': 'sobol',
        'n_init': 2,
        'n_iter': 0,
        'q_batch': 1,
        'seed': 7,
        'output_dir': str(tmp_path / 'proto_out'),
    }
    catalog.validate('optimization.study', 'args', base_args)
    for key, val in (('failure_exclusion_radius', 0.0), ('max_consecutive_failures', 7)):
        with pytest.raises(ProtocolError):
            catalog.validate('optimization.study', 'args', {**base_args, key: val})
        # 2. parametric_study_arguments rejects both overrides.
        with pytest.raises(ValueError, match='unsupported parametric study options'):
            job_mod.parametric_study_arguments(cfg, cond_rows, space_doc, req_doc, 'sobol', 2, 0, 1, 7, **{key: val})
        # 3. Direct run_parametric_optimization rejects both overrides.
        with pytest.raises(TypeError):
            opt.run_parametric_optimization(
                conds, output_dir=tmp_path / f'api_{key}', variables=('L_dom_m', 'H_dom_m'),
                bounds=((0.7, 1.3), (0.35, 0.65)), parametric_requirements=req_doc,
                method='sobol', n_init=2, n_iter=0, seed=7, workers=1, **{key: val},
            )

    # 4. Frozen input / saved report tampering on repeat/resume is rejected.
    _patch_fake_compact_batch(
        monkeypatch,
        lambda idx, bc, root, rs: _completed_batch_result(
            bc, lambda cid, c, ma, mb: {'Q_cold': 75000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
        ),
    )
    src_dir = tmp_path / 'h6_src'
    rep = opt.run_parametric_optimization(
        conds, output_dir=src_dir, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements=req_doc, method='sobol', n_init=2, n_iter=0, seed=7, workers=1,
    )
    assert rep['failure_exclusion_radius'] == 0.02 and rep['max_consecutive_failures'] == 5
    for key, bad_val in (('failure_exclusion_radius', 0.0), ('max_consecutive_failures', 7)):
        bad_dir = tmp_path / f'h6_tamper_{key}'
        bad_dir.mkdir()
        inp = json.loads((src_dir / 'optimization-input.json').read_text(encoding='utf-8'))
        inp[key] = bad_val
        (bad_dir / 'optimization-input.json').write_text(json.dumps(inp, indent=2) + '\n', encoding='utf-8')
        doc = json.loads((src_dir / 'optimization.json').read_text(encoding='utf-8'))
        doc[key] = bad_val
        (bad_dir / 'optimization.json').write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        with pytest.raises(ValueError):
            opt.repeat_parametric_optimization(
                bad_dir / 'optimization-input.json',
                output_dir=tmp_path / f'h6_rep_{key}',
                on_output_created=lambda p: None,
                workers=1,
            )
        with pytest.raises(ValueError):
            opt.resume_parametric_optimization(bad_dir / 'optimization.json', output_dir=tmp_path / f'h6_res_{key}', workers=1)


def test_h7_enabled_zones_rejected_before_flow_derivation_or_normalization(tmp_path):
    """H7: a valid continuous zoned ComputeConfig is rejected on all parametric entrypoints, never silently stripped."""
    from tm1.data_types.compute_config import ZoneInputConfig

    zoned_cfg = replace(
        _air_3d_config(),
        zones=ZoneInputConfig(
            enabled=True,
            axis='continuous',
            config={
                'n_ctrl_x': 2, 'n_ctrl_y': 2, 'symmetric_y': False, 'spline_order': 1,
                'L_bounds': [4.0, 8.0], 't_bounds': [0.3, 0.6],
                'x_decision': [6.0, 7.0, 7.0, 8.0, 0.4, 0.5, 0.4, 0.5],
            },
        ),
    )
    zoned_cfg.validate()
    space_doc = {
        'variables': ['L_dom_m', 'H_dom_m'],
        'bounds': [[0.7, 1.3], [0.35, 0.65]],
        'port_template': 'full_open',
        'arrangement': 'cross',
    }
    cond_rows = [{
        'condition_id': 'C1', 'T_in_A_K': 422.0, 'P_in_A_Pa': 192362.0, 'mass_flow_A_kg_s': 0.877528,
        'T_in_B_K': 322.0, 'P_in_B_Pa': 101325.0, 'mass_flow_B_kg_s': 1.211560,
    }]
    req_c1 = {'objective_mode': 'pareto_q_dp', 'conditions': {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}}
    req_cur = {'objective_mode': 'pareto_q_dp', 'conditions': {'current': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}}

    # 1. Direct Python API.
    with pytest.raises(ValueError, match='zones'):
        opt.run_parametric_optimization(
            [('C1', zoned_cfg, 0.877528, 1.211560)],
            output_dir=tmp_path / 'h7_direct',
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements=req_c1,
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=7,
            workers=1,
        )
    # 2. parametric_study_arguments with explicit conditions and null conditions.
    with pytest.raises(ValueError, match='zones'):
        job_mod.parametric_study_arguments(zoned_cfg, cond_rows, space_doc, req_c1, 'sobol', 2, 0, 1, 7)
    with pytest.raises(ValueError, match='zones'):
        job_mod.parametric_study_arguments(zoned_cfg, None, space_doc, req_cur, 'sobol', 2, 0, 1, 7)
    # 3. _study route with explicit conditions and null conditions.
    with pytest.raises(ValueError, match='zones'):
        job_mod._study(
            zoned_cfg.to_dict(), cond_rows, control=RunControl(),
            format='optimization_parametric_v1', parametric_space=space_doc, parametric_requirements=req_c1,
            method='sobol', n_init=2, n_iter=0, q_batch=1, seed=7, output_dir=str(tmp_path / 'h7_study_exp'), workers=1,
        )
    with pytest.raises(ValueError, match='zones'):
        job_mod._study(
            zoned_cfg.to_dict(), None, control=RunControl(),
            format='optimization_parametric_v1', parametric_space=space_doc, parametric_requirements=req_cur,
            method='sobol', n_init=2, n_iter=0, q_batch=1, seed=7, output_dir=str(tmp_path / 'h7_study_null'), workers=1,
        )


def test_m1_prescreen_accounting_splits_seed_dedupe_and_conserves_expansion():
    """M1: seed dedupe is not counted as analytic exclusion, and multi-round pool expansion conserves all points."""
    cfg = _air_3d_config()
    space = build_parametric_space(
        [('C1', cfg, 0.877528, 1.211560)],
        variables=('L_dom_m', 'H_dom_m'),
        bounds=((0.7, 1.3), (0.35, 0.65)),
        port_template='full_open',
        arrangement='cross',
    )
    # 3 analytically feasible seeds with 1 duplicate -> 0 analytic exclusions, 1 dedupe exclusion.
    init_x, _, init_summary, _ = opt.select_initial_designs(
        space, n_init=2, seed=7, initial_candidates=[[1.0, 0.5], [1.0, 0.5], [1.1, 0.5]],
    )
    assert init_x.shape == (2, 2)
    assert init_summary['seed_tested'] == 3
    assert init_summary['seed_accepted'] == 2
    assert init_summary['seed_excluded_dedupe'] == 1
    assert init_summary['seed_excluded_analytic'] == 0
    assert init_summary['exclusion_ratio'] == 0.0

    # Multi-round expansion conservation: round 0 produces 2 (< q_batch=3), round 1 produces 4 (>= 3).
    _, _, stats = opt.build_filtered_candidate_pool(
        space,
        seed=7,
        evaluated_X=np.empty((0, 2)),
        failed_X=np.empty((0, 2)),
        anchors_X=None,
        q_batch=3,
        pool_global=2,
        pool_local=0,
        pool_max_global=4,
    )
    assert stats['rounds_used'] == 2
    assert stats['pool_total'] == 6
    assert stats['pool_feasible'] == 4
    assert stats['replaced_feasible'] == 2
    assert (
        stats['excluded_dedupe']
        + stats['excluded_failure_radius']
        + stats['excluded_analytic']
        + stats['replaced_feasible']
        + stats['pool_feasible']
        == stats['pool_total']
    )
    assert len(stats['rounds']) == 2
    for r in stats['rounds']:
        assert r['excluded_dedupe'] + r['excluded_failure_radius'] + r['excluded_analytic'] + r['surviving'] == r['generated']


def test_m2_mid_solve_cancel_and_pause_serial_and_parallel(tmp_path, monkeypatch):
    """M2: cancel_check stops during a solve (not only pre-solve) and pause stops at condition boundary."""
    from tm1.applications.execution import recovery
    from tm1.applications.optimization import multi_condition
    from tm1.run_control.cancellation import CancelledError

    cfg = _air_3d_config(Nx=4, Ny=4, Nz=2)
    conds = [
        ('C1', cfg, 0.877528, 1.211560),
        ('C2', replace(cfg, fluid_A=replace(cfg.fluid_A, T_in_K=400.0)), 0.70, 0.95),
    ]
    fake_lib = tmp_path / 'fake_solver.pyd'
    fake_lib.write_bytes(b'stub')

    # 1. Serial mid-solve cancellation triggered from inside run_case via control.check_cancelled().
    entered_solve = []

    def fake_run_case_cancel(case, control, **kwargs):
        entered_solve.append(case.case_id)
        # Cancel becomes True *after* solve starts (not before).
        cancel_flag[0] = True
        control.check_cancelled()
        raise AssertionError('should have raised CancelledError')

    cancel_flag = [False]
    monkeypatch.setattr(recovery, 'run_case', fake_run_case_cancel)
    ctrl_cancel = RunControl(backend='cpp', native_library=str(fake_lib), cancel_check=lambda: cancel_flag[0])
    with pytest.raises(CancelledError):
        multi_condition.evaluate_compact_condition_batch(
            conds[:1], output_dir=tmp_path / 'mid_cancel', control=ctrl_cancel, workers=1, mid_solve_checkpoint=False,
        )
    assert len(entered_solve) == 1

    # 2. Serial mid-batch pause after condition 1 completes stops before condition 2 starts.
    solved_cids = []
    pause_flag = [False]

    def fake_solve_pause(case, config, directory, control, update, checkpoint_file, pause_check, **kwargs):
        cid = directory.name
        solved_cids.append(cid)
        pause_flag[0] = True
        summary = _make_summary(config, Q_cold=80000.0, dP_A=12000.0, dP_B=6000.0)
        return None, summary['performance']

    monkeypatch.setattr(multi_condition, '_solve_condition', fake_solve_pause)
    ctrl_ok = RunControl(backend='cpp', native_library=str(fake_lib))
    with pytest.raises(PausedRun):
        multi_condition.evaluate_compact_condition_batch(
            conds, output_dir=tmp_path / 'mid_pause_serial', control=ctrl_ok, workers=1,
            pause_check=lambda: pause_flag[0], mid_solve_checkpoint=False,
        )
    assert solved_cids == ['condition_001']

    # 3. Parallel mid-solve pause & cancel executing the REAL multi_condition._run_native_condition worker in-process.
    import concurrent.futures
    import threading
    from types import SimpleNamespace

    def _run_sync_future(fn, args, kwargs):
        fut = concurrent.futures.Future()
        try:
            fut.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            fut.set_exception(exc)
        return fut

    monkeypatch.setattr(multi_condition, '_batch_cancel', None)
    monkeypatch.setattr(multi_condition, '_batch_events', None)
    monkeypatch.setattr(multi_condition, '_batch_pause', None)

    par_submitted_cids: list[int] = []
    par_worker_b1_flags: list[bool | None] = []
    par_pause_flag = [False]

    def fake_worker_solve_pause(case, config, directory, control, update, checkpoint_file, pause_check, **kwargs):
        par_worker_b1_flags.append(kwargs.get('mid_solve_checkpoint'))
        par_pause_flag[0] = True
        # Trigger shared pause event inside the real worker path and raise PausedRun at boundary.
        multi_condition._batch_pause.set()
        raise PausedRun(directory / 'run/checkpoint.h5')

    class _RealWorkerPool:
        def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=()):
            self._shutdown_lock = threading.Lock()
            self._processes = {}
            self._executor_manager_thread_wakeup = SimpleNamespace(wakeup=lambda: None)
            if initializer is not None:
                initializer(*initargs)

        def submit(self, fn, *args, **kwargs):
            par_submitted_cids.append(args[0])
            return _run_sync_future(fn, args, kwargs)

        def shutdown(self, wait=True, cancel_futures=False):
            return None

    monkeypatch.setattr(multi_condition, '_solve_condition', fake_worker_solve_pause)
    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', _RealWorkerPool)
    with pytest.raises(PausedRun):
        multi_condition.evaluate_compact_condition_batch(
            conds, output_dir=tmp_path / 'mid_pause_parallel', control=replace(ctrl_ok, cpu_threads=2), workers=2,
            pause_check=lambda: par_pause_flag[0], mid_solve_checkpoint=False,
        )
    assert par_submitted_cids == [0]  # Condition 2 (index 1) was never submitted after pause!
    assert par_worker_b1_flags == [False]  # Real worker received mid_solve_checkpoint=False!

    # 4. Parallel mid-solve cancellation through real _run_native_condition propagates CancelledError.
    par_cancel_worker_entered: list[int] = []
    par_cancel_b1_flags: list[bool | None] = []
    par_cancel_flag = [False]

    def fake_worker_solve_cancel(case, config, directory, control, update, checkpoint_file, pause_check, **kwargs):
        par_cancel_b1_flags.append(kwargs.get('mid_solve_checkpoint'))
        par_cancel_flag[0] = True
        multi_condition._batch_cancel.set()
        control.check_cancelled()
        raise AssertionError('should have raised CancelledError inside real worker')

    class _RealCancelPool(_RealWorkerPool):
        def submit(self, fn, *args, **kwargs):
            par_cancel_worker_entered.append(args[0])
            return _run_sync_future(fn, args, kwargs)

    monkeypatch.setattr(multi_condition, '_solve_condition', fake_worker_solve_cancel)
    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', _RealCancelPool)
    ctrl_par_cancel = RunControl(backend='cpp', native_library=str(fake_lib), cpu_threads=2, cancel_check=lambda: par_cancel_flag[0])
    with pytest.raises(CancelledError):
        multi_condition.evaluate_compact_condition_batch(
            conds, output_dir=tmp_path / 'mid_cancel_parallel', control=ctrl_par_cancel, workers=2,
            mid_solve_checkpoint=False,
        )
    assert par_cancel_worker_entered == [0]
    assert par_cancel_b1_flags == [False]


def test_m3_local_perturbations_exact_truncated_gaussian_no_boundary_clip():
    """M3: local perturbations continue rejection resampling with zero clip spikes at 0.0 or 1.0."""
    anchors = np.array([[0.0, 0.0]], dtype=np.float64)
    pts_a = opt._generate_local_perturbations(anchors, n_local=512, seed=7)
    pts_b = opt._generate_local_perturbations(anchors, n_local=512, seed=7)
    assert pts_a.shape == (512, 2)
    np.testing.assert_array_equal(pts_a, pts_b)
    assert np.all((pts_a > 0.0) & (pts_a < 1.0))

    # Interior anchors whose draws finish within 8 passes remain bit-identical to the 8-pass sequence.
    interior = np.array([[0.5, 0.5]], dtype=np.float64)
    rng = np.random.default_rng(19)
    idx = rng.integers(0, 1, size=64)
    centers = interior[idx]
    expected = centers + rng.normal(0.0, opt.DEFAULT_LOCAL_SIGMA, size=(64, 2))
    assert np.all((expected > 0.0) & (expected < 1.0))
    got = opt._generate_local_perturbations(interior, n_local=64, seed=19)
    np.testing.assert_array_equal(got, expected)


def test_r2_h2_missing_eligibility_evidence_never_inferred():
    """R2-H2: missing design_eligible, research_admitted, or empty exceptions_used never infer qualification."""
    base_formal = {
        'design_eligible': True, 'research_admitted': True,
        'formal_eligible': True, 'exploration_eligible': False,
        'exceptions_used': [], 'transfer_flags': [], 'extrapolation_flags': [], 'unapproved_rejects': [],
    }
    base_expl = {
        'design_eligible': False, 'research_admitted': True,
        'formal_eligible': False, 'exploration_eligible': True,
        'exceptions_used': ['low_re_corners'], 'transfer_flags': [], 'extrapolation_flags': [], 'unapproved_rejects': [],
    }
    assert opt._summarize_coarse_qualification({'C1': base_formal}, ('C1',)) == (True, False)
    assert opt._summarize_coarse_qualification({'C1': base_expl}, ('C1',)) == (False, True)

    # 1. Missing design_eligible -> cannot infer formal from formal_eligible.
    no_design = {k: v for k, v in base_formal.items() if k != 'design_eligible'}
    assert opt._summarize_coarse_qualification({'C1': no_design}, ('C1',)) == (False, False)

    # 2. Missing research_admitted -> cannot infer exploration from exploration_eligible.
    no_research = {k: v for k, v in base_expl.items() if k != 'research_admitted'}
    assert opt._summarize_coarse_qualification({'C1': no_research}, ('C1',)) == (False, False)

    # 3. Empty exceptions_used -> cannot infer exploration from exploration_eligible alone.
    no_exc = dict(base_expl, exceptions_used=[])
    assert opt._summarize_coarse_qualification({'C1': no_exc}, ('C1',)) == (False, False)


def test_r2_h3_unfinished_prefix_before_proposal_and_nan_discrete_selection(tmp_path, monkeypatch):
    """R2-H3: saved proposals require completed/failed prefix; NaN discrete acquisition raises."""
    pytest.importorskip('botorch', reason='requires the separately authorized locked BO environment')
    import torch
    from botorch import optim as botorch_optim

    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}

    def handler(index, batch_conds, root, resume_saved):
        if index == 2:
            return _failed_batch_result(batch_conds, failure_kind='not_converged', reason='ValueError: physical fail')
        return _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {'Q_cold': 72000.0 + 5000.0 * c.geometry.L_dom_m, 'dP_A': 12000.0, 'dP_B': 8000.0},
        )

    _patch_fake_compact_batch(monkeypatch, handler)
    pause_ev = Event()

    def pause_iter2(state):
        if len(state['report']['proposals']) == 2 and len(state['report']['history']) == 4:
            pause_ev.set()

    src_dir = tmp_path / 'r2_h3_src'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds, output_dir=src_dir, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            method='qlognehvi', n_init=3, n_iter=2, seed=7, workers=1,
            on_update=pause_iter2, pause_check=pause_ev.is_set,
        )
    base_doc = json.loads((src_dir / 'optimization.json').read_text(encoding='utf-8'))
    if len(base_doc['history']) > 4:
        base_doc['history'] = base_doc['history'][:4]

    def _copy_study(tag: str, doc: dict) -> Path:
        d = tmp_path / f'r2_h3_{tag}'
        d.mkdir()
        (d / 'optimization-input.json').write_text((src_dir / 'optimization-input.json').read_text(encoding='utf-8'), encoding='utf-8')
        (d / 'optimization.json').write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        for p in src_dir.glob('design_*'):
            dst_p = d / p.name
            dst_p.mkdir()
            for f in p.iterdir():
                if f.is_file():
                    (dst_p / f.name).write_bytes(f.read_bytes())
        return d

    # 1. Paused initial design 2 while proposal 1 exists (attempts to bypass failure radius [fail2 + 0.005]).
    d_paused_init = deepcopy(base_doc)
    d_paused_init['proposals'] = d_paused_init['proposals'][:1]
    d_paused_init['history'] = d_paused_init['history'][:3]
    d_paused_init['history'][2]['status'] = 'paused'
    d_paused_init['history'][2].pop('failure_kind', None)
    fail2 = d_paused_init['initial_designs'][2]
    d_paused_init['proposals'][0]['x_decisions'] = [[fail2[0] + 0.005 * (1.3 - 0.7), fail2[1]]]
    bad1 = _copy_study('paused_init', d_paused_init)
    with pytest.raises(ValueError):
        opt.resume_parametric_optimization(bad1 / 'optimization.json', output_dir=tmp_path / 'r2_h3_out1', workers=1)

    # 2. Missing prior initial row (len(history) < n_init while proposal 1 exists).
    d_missing_init = deepcopy(base_doc)
    d_missing_init['proposals'] = d_missing_init['proposals'][:1]
    d_missing_init['history'] = d_missing_init['history'][:2]
    bad2 = _copy_study('missing_init', d_missing_init)
    with pytest.raises(ValueError):
        opt.resume_parametric_optimization(bad2 / 'optimization.json', output_dir=tmp_path / 'r2_h3_out2', workers=1)

    # 3. Partially finished iteration 1 (paused design 3) while proposal 2 already exists.
    d_partial_iter1 = deepcopy(base_doc)
    d_partial_iter1['history'][3]['status'] = 'paused'
    d_partial_iter1['history'][3]['objectives'] = None
    d_partial_iter1['history'][3]['model_y'] = None
    d_partial_iter1['history'][3]['feasible'] = None
    d_partial_iter1['history'][3]['point_verification_status'] = None
    bad3 = _copy_study('partial_iter1', d_partial_iter1)
    with pytest.raises(ValueError):
        opt.resume_parametric_optimization(bad3 / 'optimization.json', output_dir=tmp_path / 'r2_h3_out3', workers=1)

    # 4. NaN discrete acquisition output must raise ValueError (never silently return pool_phys[0]).
    space = build_parametric_space(
        conds, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        port_template='full_open', arrangement='cross',
    )
    req = validate_parametric_requirements({'objective_mode': 'pareto_q_dp', 'conditions': limits}, ('C1',))
    X_tr = np.array([[0.8, 0.4], [1.1, 0.55]], dtype=np.float64)
    Y_tr = np.array([[1.1, -0.7], [1.2, -0.6]], dtype=np.float64)
    monkeypatch.setattr(
        botorch_optim,
        'optimize_acqf_discrete',
        lambda acqf, q, choices, **kw: (torch.tensor([[float('nan'), float('nan')]], dtype=torch.double), torch.tensor([0.0], dtype=torch.double)),
    )
    with pytest.raises(ValueError, match='non-finite|screened candidate pool'):
        opt._propose_parametric_bo(
            space, X_tr, Y_tr, req, [0.95, -1.05],
            method='qlognehvi', q_batch=1, seed=7, evaluated_X=X_tr, failed_X=np.empty((0, 2)),
            anchors_X=X_tr, pool_global=64, pool_local=0, pool_max_global=128,
        )


def test_r2_h4_flipped_row_qualification_inline_keys_and_failed_recheck(tmp_path, monkeypatch):
    """R2-H4: flipped row formal flag, inline recommendation keys, and failed recheck never pollute fronts."""
    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}

    _patch_fake_compact_batch(
        monkeypatch,
        lambda idx, bc, root, rs: _completed_batch_result(
            bc, lambda cid, c, ma, mb: {'Q_cold': 75000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=False, exploration=True,
        ),
    )
    pause_ev = Event()

    def pause_after_first(state):
        if state['report']['n_evaluated'] == 1:
            pause_ev.set()

    src_dir = tmp_path / 'r2_h4_src'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds, output_dir=src_dir, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            method='sobol', n_init=2, n_iter=0, seed=7, allow_low_re_corners=True, workers=1,
            on_update=pause_after_first, pause_check=pause_ev.is_set,
        )
    base_doc = json.loads((src_dir / 'optimization.json').read_text(encoding='utf-8'))

    def _copy_with(tag: str, mutator) -> Path:
        doc = deepcopy(base_doc)
        mutator(doc)
        d = tmp_path / f'r2_h4_{tag}'
        d.mkdir()
        (d / 'optimization-input.json').write_text((src_dir / 'optimization-input.json').read_text(encoding='utf-8'), encoding='utf-8')
        (d / 'optimization.json').write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        d0 = d / 'design_0000'
        d0.mkdir()
        for f in (src_dir / 'design_0000').iterdir():
            if f.is_file():
                (d0 / f.name).write_bytes(f.read_bytes())
        return d

    # 1. Flip history[0].coarse_formal_eligible=True and request immediate pause -> must reject before any publish!
    b_flip = _copy_with('flip_formal', lambda d: d['history'][0].__setitem__('coarse_formal_eligible', True))
    live_flip = []
    with pytest.raises(ValueError):
        opt.resume_parametric_optimization(
            b_flip / 'optimization.json', output_dir=tmp_path / 'r2_h4_flip_out', workers=1,
            on_update=lambda s: live_flip.append(s), pause_check=lambda: True,
        )
    assert not live_flip and not (tmp_path / 'r2_h4_flip_out' / 'optimization.json').exists()

    # 2. Inline row keys fine_checks or recommendation_track -> rejected before publish!
    for key, val in (('fine_checks', {'status': 'passed'}), ('recommendation_track', 'formal')):
        b_inline = _copy_with(f'inline_{key}', lambda d, k=key, v=val: d['history'][0].__setitem__(k, v))
        live_in = []
        with pytest.raises(ValueError):
            opt.resume_parametric_optimization(
                b_inline / 'optimization.json', output_dir=tmp_path / f'r2_h4_in_{key}', workers=1,
                on_update=lambda s: live_in.append(s),
            )
        assert not live_in

    # 3. Retained batch recheck mismatch turns row 0 into 'error' and excludes it from usable/front counts!
    _patch_fake_compact_batch(
        monkeypatch,
        lambda idx, bc, root, rs: _completed_batch_result(
            bc, lambda cid, c, ma, mb: {'Q_cold': 99999.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
            formal=False, exploration=True,
        ),
    )
    out_recheck = tmp_path / 'r2_h4_recheck_fail'
    with pytest.raises(ValueError, match='objectives differ'):
        opt.resume_parametric_optimization(src_dir / 'optimization.json', output_dir=out_recheck, workers=1)
    saved_err = json.loads((out_recheck / 'optimization.json').read_text(encoding='utf-8'))
    assert saved_err['history'][0]['status'] == 'error'
    assert saved_err['n_usable'] == 0 and saved_err['coarse_pareto_indices'] == []
    assert saved_err['exploration_coarse_pareto_indices'] == []


def test_r2_h5_dual_write_fatal_save_case_and_tampered_failed_batch_rejected(tmp_path, monkeypatch, native_control):
    """R2-H5: dual-write crash with save_case batch.json and tampered failed batches are rejected on resume."""
    from tm1.file_io import case_io

    cfg = _air_3d_config(Nx=4, Ny=4, Nz=2)
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 1000.0, 'dP_A_max_Pa': 500000.0, 'dP_B_max_Pa': 500000.0}}

    # 1. Dual-write crash: save_case raises OSError (batch.json writes status='failed', stage='save_case'),
    #    then study optimization.json write fails when recording fatal_error, leaving status='running' on disk.
    orig_write_text = opt.write_text

    def fail_on_fatal_opt_write(path, text):
        if Path(path).name == 'optimization.json' and '"fatal_error"' in text:
            raise OSError('simulated crash before fatal optimization.json write')
        return orig_write_text(path, text)

    orig_save_case = case_io.save_case
    monkeypatch.setattr(case_io, 'save_case', lambda case, path: (_ for _ in ()).throw(OSError('disk full on save_case')))
    monkeypatch.setattr(opt, 'write_text', fail_on_fatal_opt_write)
    dual_dir = tmp_path / 'r2_h5_dual'
    with pytest.raises(OSError, match='disk full on save_case'):
        opt.run_parametric_optimization(
            conds, output_dir=dual_dir, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            method='sobol', n_init=2, n_iter=0, seed=7, control=native_control, workers=1,
        )
    # Disk optimization.json stayed 'running' while design_0000/batch.json recorded fatal save_case OSError!
    stale_doc = json.loads((dual_dir / 'optimization.json').read_text(encoding='utf-8'))
    assert stale_doc['status'] == 'running' and stale_doc['history'][0]['status'] == 'running'
    batch0 = json.loads((dual_dir / 'design_0000/batch.json').read_text(encoding='utf-8'))
    assert batch0['status'] == 'failed' and batch0['conditions'][0]['stage'] == 'save_case'

    monkeypatch.setattr(opt, 'write_text', orig_write_text)
    monkeypatch.setattr(case_io, 'save_case', orig_save_case)
    with pytest.raises(ValueError, match='fatal|save_case|batch'):
        opt.resume_parametric_optimization(
            dual_dir / 'optimization.json', output_dir=tmp_path / 'r2_h5_dual_resumed',
            control=native_control, workers=1,
        )

    # 2. Tampered failed batch.json cases (swapped design input, high-Re policy, all-completed conditions)
    #    vs legitimate physical 'other' (FloatingPointError at stage='solve') skipped without retry!
    def handler_phys_other(index, batch_conds, root, resume_saved):
        if index == 0:
            return _failed_batch_result(
                batch_conds, failure_kind='other',
                reason='FloatingPointError: coupled model-h line search overflow',
            )
        return _completed_batch_result(
            batch_conds, lambda cid, c, ma, mb: {'Q_cold': 75000.0, 'dP_A': 12000.0, 'dP_B': 8000.0},
        )

    calls = _patch_fake_compact_batch(monkeypatch, handler_phys_other)
    pause_ev = Event()

    def pause_at_two(state):
        if state['report']['n_evaluated'] == 2:
            pause_ev.set()

    src_dir = tmp_path / 'r2_h5_src'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds, output_dir=src_dir, variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
            parametric_requirements={'objective_mode': 'pareto_q_dp', 'conditions': limits},
            method='sobol', n_init=3, n_iter=0, seed=7, workers=1,
            on_update=pause_at_two, pause_check=pause_ev.is_set,
        )
    # True physical 'other' (FloatingPointError at stage='solve') resumes cleanly without retrying design 0!
    before = len(calls)
    ok_res = opt.resume_parametric_optimization(src_dir / 'optimization.json', output_dir=tmp_path / 'r2_h5_ok', workers=1)
    assert ok_res['status'] == 'completed' and ok_res['n_failed'] == 1 and ok_res['failure_counts']['other'] == 1
    assert len(calls) - before == 2

    def _clone_and_tamper(tag: str, tamper_fn) -> Path:
        d = tmp_path / f'r2_h5_bad_{tag}'
        d.mkdir()
        for name in ('optimization-input.json', 'optimization.json'):
            (d / name).write_bytes((src_dir / name).read_bytes())
        for sub in ('design_0000', 'design_0001'):
            (d / sub).mkdir()
            for f in (src_dir / sub).iterdir():
                if f.is_file():
                    (d / sub / f.name).write_bytes(f.read_bytes())
        tamper_fn(d)
        return d

    # 2a. Swapped design_0000 batch-input.json with design_0001's batch-input.json.
    b_swap = _clone_and_tamper(
        'swap',
        lambda d: (d / 'design_0000/batch-input.json').write_bytes((d / 'design_0001/batch-input.json').read_bytes()),
    )
    with pytest.raises(ValueError):
        opt.resume_parametric_optimization(b_swap / 'optimization.json', output_dir=tmp_path / 'r2_h5_out_swap', workers=1)

    # 2b. High-Re policy tampered in design_0000/batch.json.
    def _tamper_policy(d: Path) -> None:
        p = d / 'design_0000/batch.json'
        doc = json.loads(p.read_text(encoding='utf-8'))
        doc['allow_nu_re_extrapolation'] = True
        p.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')

    b_pol = _clone_and_tamper('policy', _tamper_policy)
    with pytest.raises(ValueError):
        opt.resume_parametric_optimization(b_pol / 'optimization.json', output_dir=tmp_path / 'r2_h5_out_pol', workers=1)

    # 2c. All conditions flipped to 'completed' in design_0000/batch.json while leaving stale failure_kind.
    def _tamper_conds(d: Path) -> None:
        p = d / 'design_0000/batch.json'
        doc = json.loads(p.read_text(encoding='utf-8'))
        for c in doc['conditions']:
            c['status'] = 'completed'
        p.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')

    b_cond = _clone_and_tamper('all_completed', _tamper_conds)
    with pytest.raises(ValueError):
        opt.resume_parametric_optimization(b_cond / 'optimization.json', output_dir=tmp_path / 'r2_h5_out_cond', workers=1)


def test_r3_h5a_pause_or_cancel_during_resume_recheck_stays_resumable(tmp_path, monkeypatch):
    """R3-H5a: pausing or cancelling during resume recheck of a completed design keeps the archive resumable."""
    from tm1.applications.optimization import multi_condition
    from tm1.run_control.cancellation import CancelledError

    cfg = _air_3d_config(Nx=4, Ny=4, Nz=2)
    conds = [
        ('C1', cfg, 0.877528, 1.211560),
        ('C2', replace(cfg, fluid_A=replace(cfg.fluid_A, T_in_K=400.0)), 0.70, 0.95),
    ]
    req = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {
            'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 50000.0, 'dP_B_max_Pa': 50000.0},
            'C2': {'Q_min_W': 40000.0, 'dP_A_max_Pa': 50000.0, 'dP_B_max_Pa': 50000.0},
        },
    }
    fake_lib = tmp_path / 'fake_solver.pyd'
    fake_lib.write_bytes(b'stub')
    ctrl = RunControl(backend='cpp', native_library=str(fake_lib))

    # Use _patch_fake_compact_batch to produce design 0 completed + design 1 paused, then run REAL
    # multi_condition.evaluate_compact_condition_batch during resume recheck so its publish() + check_stop()
    # writes status='running' -> 'paused'/'cancelled' on design_0000/batch.json exactly as in production!
    def init_handler(index, batch_conds, root, resume_saved):
        if index == 1:
            raise PausedRun(root / 'batch.json')
        return _completed_batch_result(batch_conds, lambda cid, c, ma, mb: {'Q_cold': 80000.0, 'dP_A': 12000.0, 'dP_B': 6000.0})

    _patch_fake_compact_batch(monkeypatch, init_handler)
    paused_src = tmp_path / 'h5a_paused_src'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=paused_src,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.20, 0.30), (0.06, 0.10)),
            parametric_requirements=req,
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=19,
            control=ctrl,
            workers=1,
        )
    src_opt_bytes = (paused_src / 'optimization.json').read_bytes()
    src_batch0_bytes = (paused_src / 'design_0000/batch.json').read_bytes()

    # Restore REAL evaluate_compact_condition_batch and trigger pause / cancel right after batch.json publish!
    monkeypatch.undo()
    from tm1.file_io import text_file
    orig_write_text = text_file.write_text
    for interrupt_kind in ('pause', 'cancel'):
        triggered = [False]

        def intercept_write(path, text):
            orig_write_text(path, text)
            if Path(path).name == 'batch.json' and Path(path).parent.name == 'design_0000':
                triggered[0] = True

        monkeypatch.setattr(text_file, 'write_text', intercept_write)
        interrupted_dir = tmp_path / f'h5a_interrupted_{interrupt_kind}'
        if interrupt_kind == 'pause':
            with pytest.raises(PausedRun):
                opt.resume_parametric_optimization(
                    paused_src / 'optimization.json',
                    output_dir=interrupted_dir,
                    control=ctrl,
                    workers=1,
                    pause_check=lambda: triggered[0],
                )
        else:
            cancel_ctrl = RunControl(backend='cpp', native_library=str(fake_lib), cancel_check=lambda: triggered[0])
            with pytest.raises(CancelledError):
                opt.resume_parametric_optimization(
                    paused_src / 'optimization.json',
                    output_dir=interrupted_dir,
                    control=cancel_ctrl,
                    workers=1,
                )
        assert triggered[0] is True
        # Original source archive must stay untouched.
        assert (paused_src / 'optimization.json').read_bytes() == src_opt_bytes
        assert (paused_src / 'design_0000/batch.json').read_bytes() == src_batch0_bytes
        interrupted_opt = json.loads((interrupted_dir / 'optimization.json').read_text(encoding='utf-8'))
        assert interrupted_opt['status'] == ('paused' if interrupt_kind == 'pause' else 'cancelled')
        assert interrupted_opt['history'][0]['status'] == 'completed'
        assert interrupted_opt['n_usable'] == 1
        assert interrupted_opt['coarse_pareto_indices'] == [0]

        # Now resume the interrupted archive a SECOND time; design 0 must NOT be recomputed and design 1 completes.
        monkeypatch.setattr(text_file, 'write_text', orig_write_text)
        recheck_calls = _patch_fake_compact_batch(
            monkeypatch,
            lambda idx, bc, rt, rs: _completed_batch_result(
                bc,
                lambda cid, c, ma, mb: {
                    'Q_cold': 80000.0 if idx == 0 else 86000.0,
                    'dP_A': 12000.0 if idx == 0 else 11000.0,
                    'dP_B': 6000.0 if idx == 0 else 5500.0,
                },
            ),
        )
        resumed_dir = tmp_path / f'h5a_resumed_{interrupt_kind}'
        final_rec = opt.resume_parametric_optimization(
            interrupted_dir / 'optimization.json',
            output_dir=resumed_dir,
            control=ctrl,
            workers=1,
        )
        assert final_rec['status'] == 'completed'
        assert final_rec['n_usable'] == 2
        assert final_rec['coarse_pareto_indices'] == [1]
        assert final_rec['history'][0]['objectives'] == interrupted_opt['history'][0]['objectives']
        assert len(recheck_calls) == 2
        assert recheck_calls[0]['resume_saved'] is True
        monkeypatch.setattr(opt, 'evaluate_compact_condition_batch', multi_condition.evaluate_compact_condition_batch)

    # Also verify defense-in-depth: an interrupted archive whose batch.json was left 'paused' with all
    # conditions 'completed' is accepted, whereas a batch.json with status='failed' or an unfinished condition is rejected.
    interrupted_copy = tmp_path / 'h5a_left_paused_batch'
    interrupted_copy.mkdir()
    (interrupted_copy / 'optimization-input.json').write_bytes((paused_src / 'optimization-input.json').read_bytes())
    (interrupted_copy / 'optimization.json').write_bytes((paused_src / 'optimization.json').read_bytes())
    (interrupted_copy / 'design_0000').mkdir()
    for f in (paused_src / 'design_0000').iterdir():
        if f.is_file():
            (interrupted_copy / 'design_0000' / f.name).write_bytes(f.read_bytes())
    b0 = json.loads((interrupted_copy / 'design_0000/batch.json').read_text(encoding='utf-8'))
    b0['status'] = 'paused'
    (interrupted_copy / 'design_0000/batch.json').write_text(json.dumps(b0, indent=2) + '\n', encoding='utf-8')
    _patch_fake_compact_batch(
        monkeypatch,
        lambda idx, bc, rt, rs: _completed_batch_result(bc, lambda cid, c, ma, mb: {'Q_cold': 80000.0, 'dP_A': 12000.0, 'dP_B': 6000.0}),
    )
    ok_rec = opt.resume_parametric_optimization(
        interrupted_copy / 'optimization.json', output_dir=tmp_path / 'h5a_left_paused_out', control=ctrl, workers=1,
    )
    assert ok_rec['status'] == 'completed'

    # Unfinished condition inside 'paused' batch.json for a completed design must still be rejected.
    b0['conditions'][1]['status'] = 'paused'
    (interrupted_copy / 'design_0000/batch.json').write_text(json.dumps(b0, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError):
        opt.resume_parametric_optimization(
            interrupted_copy / 'optimization.json', output_dir=tmp_path / 'h5a_unfinished_cond_out', control=ctrl, workers=1,
        )


def test_r3_h5b_broken_process_pool_dual_write_rejected_and_floating_point_allowed(tmp_path, monkeypatch):
    """R3-H5b: BrokenProcessPool dual-write crash is rejected as fatal; real solve FloatingPointError remains reusable."""
    import concurrent.futures
    import threading
    from concurrent.futures.process import BrokenProcessPool
    from types import SimpleNamespace

    cfg = _air_3d_config(Nx=4, Ny=4, Nz=2)
    conds = [
        ('C1', cfg, 0.877528, 1.211560),
        ('C2', replace(cfg, fluid_A=replace(cfg.fluid_A, T_in_K=400.0)), 0.70, 0.95),
    ]
    req = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {
            'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 50000.0, 'dP_B_max_Pa': 50000.0},
            'C2': {'Q_min_W': 40000.0, 'dP_A_max_Pa': 50000.0, 'dP_B_max_Pa': 50000.0},
        },
    }
    fake_lib = tmp_path / 'fake_solver.pyd'
    fake_lib.write_bytes(b'stub')
    ctrl = RunControl(backend='cpp', native_library=str(fake_lib), cpu_threads=2)

    # 1. Parallel BrokenProcessPool dual-write crash (study fatal_error write fails -> optimization.json stays 'running').
    class _BrokenPool:
        def __init__(self, max_workers=None, mp_context=None, initializer=None, initargs=()):
            self._shutdown_lock = threading.Lock()
            self._processes = {}
            self._executor_manager_thread_wakeup = SimpleNamespace(wakeup=lambda: None)
            self._events = initargs[1] if len(initargs) > 1 else None

        def submit(self, fn, *args, **kwargs):
            idx = args[0]
            if self._events is not None:
                self._events.put((idx, 'update', {'stage': 'solve'}))
            fut = concurrent.futures.Future()
            fut.set_exception(BrokenProcessPool('A process in the process pool was terminated abruptly'))
            return fut

        def shutdown(self, wait=True, cancel_futures=False):
            return None

    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', _BrokenPool)
    orig_opt_write = opt.write_text

    def fail_fatal_opt_write(path, text):
        if Path(path).name == 'optimization.json' and '"fatal_error"' in text:
            raise OSError('simulated dual-write failure on optimization.json')
        return orig_opt_write(path, text)

    monkeypatch.setattr(opt, 'write_text', fail_fatal_opt_write)
    broken_dir = tmp_path / 'h5b_broken_pool'
    with pytest.raises(BrokenProcessPool):
        opt.run_parametric_optimization(
            conds,
            output_dir=broken_dir,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.20, 0.30), (0.06, 0.10)),
            parametric_requirements=req,
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=23,
            control=ctrl,
            workers=2,
        )
    monkeypatch.setattr(opt, 'write_text', orig_opt_write)
    # Disk optimization.json stayed 'running' while design_0000/batch.json recorded BrokenProcessPool at stage='solve'.
    b0 = json.loads((broken_dir / 'design_0000/batch.json').read_text(encoding='utf-8'))
    assert b0['status'] == 'failed'
    assert 'BrokenProcessPool' in (b0.get('reason') or '')
    assert b0['conditions'][0]['stage'] == 'solve'
    assert b0['conditions'][0]['status'] == 'failed'

    live_updates = []
    out_broken = tmp_path / 'h5b_broken_resumed'
    with pytest.raises(ValueError, match='fatal'):
        opt.resume_parametric_optimization(
            broken_dir / 'optimization.json',
            output_dir=out_broken,
            control=ctrl,
            workers=1,
            on_update=live_updates.append,
        )
    assert not out_broken.exists()
    assert live_updates == []

    # 2. Intermediate mid-batch state: batch.json still 'running' while condition 0 recorded BrokenProcessPool at stage='solve'.
    mid_dir = tmp_path / 'h5b_mid_running'
    mid_dir.mkdir()
    for name in ('optimization-input.json', 'optimization.json'):
        (mid_dir / name).write_bytes((broken_dir / name).read_bytes())
    (mid_dir / 'design_0000').mkdir()
    for f in (broken_dir / 'design_0000').iterdir():
        if f.is_file():
            (mid_dir / 'design_0000' / f.name).write_bytes(f.read_bytes())
    b_mid = json.loads((mid_dir / 'design_0000/batch.json').read_text(encoding='utf-8'))
    b_mid['status'] = 'running'
    b_mid['reason'] = None
    (mid_dir / 'design_0000/batch.json').write_text(json.dumps(b_mid, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='fatal'):
        opt.resume_parametric_optimization(
            mid_dir / 'optimization.json', output_dir=tmp_path / 'h5b_mid_out', control=ctrl, workers=1,
        )

    # 3. Unrecognized exception name at stage='solve' must also be treated as fatal (not trusted as physical evidence).
    b_unk = json.loads((mid_dir / 'design_0000/batch.json').read_text(encoding='utf-8'))
    b_unk['status'] = 'failed'
    b_unk['reason'] = 'One or more conditions failed; no aggregate objectives'
    for c in b_unk['conditions']:
        c['reason'] = 'UnrecognizedWorkerCrash: terminated unexpectedly'
    (mid_dir / 'design_0000/batch.json').write_text(json.dumps(b_unk, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='fatal'):
        opt.resume_parametric_optimization(
            mid_dir / 'optimization.json', output_dir=tmp_path / 'h5b_unk_out', control=ctrl, workers=1,
        )

    # 4. Positive control: real physical FloatingPointError at stage='solve' IS accepted as failure_kind='other' and reused.
    monkeypatch.undo()
    calls = _patch_fake_compact_batch(
        monkeypatch,
        lambda idx, bc, rt, rs: (
            _failed_batch_result(bc, failure_kind='other', reason='FloatingPointError: NaN pressure residual')
            if idx == 0
            else (
                (_ for _ in ()).throw(PausedRun(rt / 'batch.json'))
                if idx == 1 and not rs and len(calls) == 2
                else _completed_batch_result(bc, lambda cid, c, ma, mb: {'Q_cold': 82000.0, 'dP_A': 12000.0, 'dP_B': 6000.0})
            )
        ),
    )
    fp_src = tmp_path / 'h5b_fp_src'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=fp_src,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.20, 0.30), (0.06, 0.10)),
            parametric_requirements=req,
            method='sobol',
            n_init=2,
            n_iter=0,
            seed=23,
            control=RunControl(backend='cpp', native_library=str(fake_lib)),
            workers=1,
        )
    before = len(calls)
    fp_resumed = opt.resume_parametric_optimization(
        fp_src / 'optimization.json', output_dir=tmp_path / 'h5b_fp_resumed', workers=1,
    )
    assert fp_resumed['status'] == 'completed'
    assert fp_resumed['n_failed'] == 1
    assert fp_resumed['history'][0]['failure_kind'] == 'other'
    assert len(calls) - before == 1  # design 0 verified physical FloatingPointError was skipped without retry


def test_r3_h5c_swapped_same_kind_failed_batch_json_and_format_backend_rejected(tmp_path, monkeypatch):
    """R3-H5c: swapping batch.json between two same-kind failed designs or tampering format/backend is rejected."""
    import shutil

    cfg = _air_3d_config(Nx=4, Ny=4, Nz=2)
    conds = [
        ('C1', cfg, 0.877528, 1.211560),
        ('C2', replace(cfg, fluid_A=replace(cfg.fluid_A, T_in_K=400.0)), 0.70, 0.95),
    ]
    req = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {
            'C1': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 50000.0, 'dP_B_max_Pa': 50000.0},
            'C2': {'Q_min_W': 40000.0, 'dP_A_max_Pa': 50000.0, 'dP_B_max_Pa': 50000.0},
        },
    }
    phase = ['first']

    def handler(index, batch_conds, root, resume_saved):
        if index in (0, 1):
            share = 0.05630931208 if index == 0 else 0.05105802337
            cid0 = batch_conds[0][0]
            cid1 = batch_conds[1][0]
            cond_rows = [
                {
                    'condition_id': cid0,
                    'status': 'failed',
                    'stage': 'qualification',
                    'failure_kind': 'applicability',
                    'reason': f'ValueError: low-Re share {share:.6f} exceeds 5%',
                    'case_id': f'batch-{index}:{cid0}',
                    'case_file': 'condition_001/case.yaml',
                    'directory': 'condition_001',
                    'eligibility': {
                        'design_eligible': False,
                        'research_admitted': False,
                        'formal_eligible': False,
                        'exploration_eligible': False,
                        'low_re_heat_share': {'A': None, 'B': share},
                    },
                },
                {
                    'condition_id': cid1,
                    'status': 'completed',
                    'stage': 'qualification',
                    'reason': None,
                    'case_id': f'batch-{index}:{cid1}',
                    'case_file': 'condition_002/case.yaml',
                    'directory': 'condition_002',
                    'eligibility': {
                        'design_eligible': True,
                        'research_admitted': True,
                        'formal_eligible': True,
                        'exploration_eligible': False,
                        'low_re_heat_share': {'A': None, 'B': 0.01},
                    },
                },
            ]
            # Also save condition_001/case.yaml with this design's own case_id and condition_001/input.json.
            c1_dir = root / 'condition_001'
            c1_dir.mkdir(parents=True, exist_ok=True)
            (c1_dir / 'case.yaml').write_text(f'case_id: batch-{index}:{cid0}\n', encoding='utf-8')
            (c1_dir / 'input.json').write_text(json.dumps(batch_conds[0][1].to_dict(), indent=2) + '\n', encoding='utf-8')
            return {
                'status': 'failed',
                'reason': 'One or more conditions failed; no aggregate objectives',
                'conditions': cond_rows,
                'summaries': {},
            }
        if phase[0] == 'first':
            raise PausedRun(root / 'batch.json')
        return _completed_batch_result(batch_conds, lambda cid, c, ma, mb: {'Q_cold': 85000.0, 'dP_A': 12000.0, 'dP_B': 6000.0})

    calls = _patch_fake_compact_batch(monkeypatch, handler)
    src_dir = tmp_path / 'h5c_src'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=src_dir,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.20, 0.30), (0.06, 0.10)),
            parametric_requirements=req,
            method='sobol',
            n_init=3,
            n_iter=0,
            seed=29,
            workers=1,
        )
    phase[0] = 'resume'

    def _clone(tag: str) -> Path:
        d = tmp_path / f'h5c_{tag}'
        shutil.copytree(src_dir, d)
        return d

    # 1. Swap ONLY design_0001/batch.json with design_0000/batch.json (same failure_kind='applicability', same policy/cids).
    d_swap = _clone('swap_batch_json')
    (d_swap / 'design_0001/batch.json').write_bytes((d_swap / 'design_0000/batch.json').read_bytes())
    live = []
    out_swap = tmp_path / 'h5c_out_swap'
    with pytest.raises(ValueError):
        opt.resume_parametric_optimization(
            d_swap / 'optimization.json', output_dir=out_swap, workers=1, on_update=live.append,
        )
    assert not out_swap.exists()
    assert live == []

    # 2. Early failure where eligibility matches identically, but case.yaml case_id does not match swapped batch.json.
    d_case_id = _clone('swap_case_id')
    b1 = json.loads((d_case_id / 'design_0001/batch.json').read_text(encoding='utf-8'))
    b1['conditions'][0]['case_id'] = 'batch-0:C1'
    (d_case_id / 'design_0001/batch.json').write_text(json.dumps(b1, indent=2) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='case_id'):
        opt.resume_parametric_optimization(
            d_case_id / 'optimization.json', output_dir=tmp_path / 'h5c_out_case_id', workers=1,
        )

    # 3. Early failure where condition_001/input.json belongs to design 0 instead of design 1.
    d_cin = _clone('swap_cond_input')
    (d_cin / 'design_0001/condition_001/input.json').write_bytes(
        (d_cin / 'design_0000/condition_001/input.json').read_bytes()
    )
    with pytest.raises(ValueError, match='input.json'):
        opt.resume_parametric_optimization(
            d_cin / 'optimization.json', output_dir=tmp_path / 'h5c_out_cin', workers=1,
        )

    # 4. Tampering batch.json format or backend (even with batch-input.json removed) must be rejected.
    for field, bad_val in (('format', 'unknown_batch_v0'), ('backend', 'unknown')):
        d_fmt = _clone(f'bad_{field}')
        bf = json.loads((d_fmt / 'design_0001/batch.json').read_text(encoding='utf-8'))
        bf[field] = bad_val
        (d_fmt / 'design_0001/batch.json').write_text(json.dumps(bf, indent=2) + '\n', encoding='utf-8')
        if field == 'format':
            (d_fmt / 'design_0001/batch-input.json').unlink()
        with pytest.raises(ValueError):
            opt.resume_parametric_optimization(
                d_fmt / 'optimization.json', output_dir=tmp_path / f'h5c_out_{field}', workers=1,
            )

    # 5. Positive control: unmodified archive resumes cleanly and skips both verified failed designs.
    before = len(calls)
    resumed = opt.resume_parametric_optimization(
        src_dir / 'optimization.json', output_dir=tmp_path / 'h5c_out_ok', workers=1,
    )
    assert resumed['status'] == 'completed'
    assert resumed['n_failed'] == 2
    assert resumed['n_usable'] == 1
    assert len(calls) - before == 1  # only design 2 evaluated


def test_r4_h5a_target_batch_permission_error_clears_completed_row_and_recomputes_front(tmp_path, monkeypatch):
    """R4-H5a: PermissionError reading target design_0000/batch.json marks row error and drops it from front/HV."""
    cfg = _air_3d_config(Nx=4, Ny=4, Nz=2)
    conds = [('C1_rated', cfg, 0.877528, 1.211560)]
    req = {
        'objective_mode': 'pareto_q_dp',
        'conditions': {
            'C1_rated': {'Q_min_W': 50000.0, 'dP_A_max_Pa': 50000.0, 'dP_B_max_Pa': 50000.0},
        },
    }
    fake_lib = tmp_path / 'fake_solver.pyd'
    fake_lib.write_bytes(b'stub')
    ctrl = RunControl(backend='cpp', native_library=str(fake_lib))

    # Build a 10-design completed + 1-design paused P-2 single-condition study where design 0 is on the Pareto front
    # ([0, 9]) and design 8 is dominated only by design 0, so dropping design 0 changes front [0, 9] -> [8, 9] and HV.
    # Design performance table: (Q_cold, dP_A, dP_B) -> U = Q_cold / 50000, R = max(dP_A, dP_B) / 50000.
    # ref_point = [0.95, -1.05].
    perf_table = [
        (75000.0, 20000.0, 10000.0),  # 0: U=1.50, -R=-0.40 (dominates 8; on front [0, 9])
        (55000.0, 45000.0, 10000.0),  # 1: dominated
        (56000.0, 44000.0, 10000.0),  # 2: dominated
        (57000.0, 43000.0, 10000.0),  # 3: dominated
        (58000.0, 42000.0, 10000.0),  # 4: dominated
        (59000.0, 41000.0, 10000.0),  # 5: dominated
        (60000.0, 40000.0, 10000.0),  # 6: dominated
        (61000.0, 39000.0, 10000.0),  # 7: dominated
        (70000.0, 25000.0, 10000.0),  # 8: U=1.40, -R=-0.50 (front member once design 0 is dropped)
        (65000.0, 10000.0, 5000.0),   # 9: U=1.30, -R=-0.20 (on front [0, 9] and [8, 9])
    ]

    def init_handler(index, batch_conds, root, resume_saved):
        if index == 10:
            raise PausedRun(root / 'batch.json')
        q_val, dpa, dpb = perf_table[index]
        return _completed_batch_result(
            batch_conds,
            lambda cid, c, ma, mb: {'Q_cold': q_val, 'dP_A': dpa, 'dP_B': dpb},
        )

    _patch_fake_compact_batch(monkeypatch, init_handler)
    paused_src = tmp_path / 'r4_h5a_p2_paused'
    with pytest.raises(PausedRun):
        opt.run_parametric_optimization(
            conds,
            output_dir=paused_src,
            variables=('L_dom_m', 'H_dom_m'),
            bounds=((0.20, 0.30), (0.06, 0.10)),
            parametric_requirements=req,
            method='sobol',
            n_init=11,
            n_iter=0,
            seed=31,
            control=ctrl,
            workers=1,
        )
    src_doc = json.loads((paused_src / 'optimization.json').read_text(encoding='utf-8'))
    assert src_doc['n_usable'] == 10
    assert src_doc['coarse_pareto_indices'] == [0, 9]
    # Exact HV of [0:(1.50,-0.40), 9:(1.30,-0.20)] above [0.95,-1.05]:
    # (1.30 - 0.95) * (-0.20 - (-1.05)) + (1.50 - 1.30) * (-0.40 - (-1.05)) = 0.35*0.85 + 0.20*0.65 = 0.4275
    assert src_doc['hypervolume'] == pytest.approx(0.4275, abs=1e-12)

    # Restore real evaluate_compact_condition_batch and make ONLY reading the TARGET out_dir/design_0000/batch.json
    # raise PermissionError (source archive reads and precheck stay normal).
    monkeypatch.undo()
    out_dir = tmp_path / 'r4_h5a_perm_err_out'
    target_batch0 = (out_dir / 'design_0000' / 'batch.json').resolve()
    orig_read_text = Path.read_text

    def fail_target_batch0_read(self: Path, *args, **kwargs):
        if self.resolve() == target_batch0:
            raise PermissionError(f'simulated read denial on {self}')
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', fail_target_batch0_read)
    live_reports: list[dict] = []
    with pytest.raises(PermissionError, match='simulated read denial'):
        opt.resume_parametric_optimization(
            paused_src / 'optimization.json',
            output_dir=out_dir,
            control=ctrl,
            workers=1,
            on_update=lambda rec: live_reports.append(deepcopy(rec)),
        )
    monkeypatch.setattr(Path, 'read_text', orig_read_text)
    assert live_reports, 'expected at least one live report before failure'
    saved_doc = json.loads((out_dir / 'optimization.json').read_text(encoding='utf-8'))
    last_live = live_reports[-1]['report']
    # Exact HV of [8:(1.40,-0.50), 9:(1.30,-0.20)] above [0.95,-1.05]:
    # (1.30 - 0.95) * (-0.20 - (-1.05)) + (1.40 - 1.30) * (-0.50 - (-1.05)) = 0.35*0.85 + 0.10*0.55 = 0.3525
    expected_hv = 0.3525
    for report in (saved_doc, last_live):
        assert report['status'] == 'failed'
        assert report['stop_reason'] == 'fatal_error'
        row0 = report['history'][0]
        assert row0['status'] == 'error'
        assert row0['objectives'] is None
        assert row0['model_y'] is None
        assert 'failure_kind' not in row0
        assert report['n_usable'] == 9
        assert report['n_failed'] == 0
        assert report['coarse_pareto_indices'] == [8, 9]
        assert report['formal_coarse_pareto_indices'] == [8, 9]
        assert report['hypervolume'] == pytest.approx(expected_hv, abs=1e-12)
        assert report['formal_hypervolume'] == pytest.approx(expected_hv, abs=1e-12)


def test_parametric_uncapped_low_re_records_share_and_pr4b_archive_loads_readonly(tmp_path, monkeypatch):
    """Parametric path removes the 5% cap, records per-side shares in exploration track, and reads PR 4b 0.05 archives."""
    from tm1.postprocess.verification_policy import detect_transfer_and_extrapolation_flags

    cfg = _air_3d_config()
    conds = [('C1', cfg, 0.877528, 1.211560)]
    limits = {'C1': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}
    req = {'objective_mode': 'pareto_q_dp', 'conditions': limits}

    qual_low_re = {
        'design': {'status': 'rejected', 'eligible': False, 'reasons': ['applicability'],
                   'requirements': {'applicability': False, 'model_scope': True}},
        'optimization': {'status': 'failed', 'passed': False, 'reasons': ['applicability'], 'deferred': []},
        'model_scope': {'passed': True},
    }
    claims_low_re = {
        'extrapolated': True,
        'ranges': [{
            'group': 'final', 'side': 'B', 'source': ['nu_raw', 'water', 'Gyroid'],
            'status': 'outside_limit', 'extrapolated': True,
        }],
    }
    corner_over_5pct = {
        'passed': True, 'max_heat_share': 1.0, 'reasons': [],
        'sides': {'A': {'heat_share': 0.14}, 'B': {'heat_share': 0.42}},
        'outside_checks': [{
            'group': 'final', 'side': 'B', 'quantity': 'Re',
            'source': ['nu_raw', 'water', 'Gyroid'], 'status': 'outside_limit',
        }],
    }
    real_elig = detect_transfer_and_extrapolation_flags(
        {}, qual_low_re, claims_low_re, {'passed': True, 'strict_passed': False, 'low_re_corners': corner_over_5pct},
        max_low_re_heat_share_cap=1.0,
    )
    assert real_elig['formal_eligible'] is False
    assert real_elig['exploration_eligible'] is True
    assert real_elig['low_re_heat_share'] == {'A': 0.14, 'B': 0.42}

    def handler_over_5pct(index, batch_conds, root, resume_saved):
        cid, c, _, _ = batch_conds[0]
        summary = _make_summary(c, Q_cold=80000.0 + index * 1000.0, dP_A=12000.0, dP_B=6000.0, formal=False, exploration=True)
        summary['eligibility'] = {**real_elig, 'drag_sources': summary['drag_sources']}
        return {
            'status': 'completed',
            'reason': None,
            'summaries': {cid: summary},
            'conditions': [{
                'condition_id': cid, 'status': 'completed', 'stage': 'qualification', 'reason': None,
                'eligibility': summary['eligibility'], 'drag_sources': summary['drag_sources'],
            }],
        }

    calls = _patch_fake_compact_batch(monkeypatch, handler_over_5pct)
    uncapped_dir = tmp_path / 'uncapped_study'
    rep = opt.run_parametric_optimization(
        conds, output_dir=uncapped_dir,
        variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements=req, method='sobol', n_init=2, n_iter=0,
        allow_low_re_corners=True, workers=1,
    )
    assert rep['max_low_re_heat_share'] == 1.0
    assert calls[0]['max_low_re_heat_share'] == 1.0
    assert calls[0]['low_re_eligibility_cap'] == 1.0
    assert rep['n_usable'] == 2
    assert rep['n_coarse_formal'] == 0
    assert rep['n_coarse_exploration'] == 2
    assert rep['formal_hypervolume'] == 0.0
    assert rep['exploration_hypervolume'] is not None and rep['exploration_hypervolume'] > 0.0
    for row in rep['history']:
        assert row['coarse_formal_eligible'] is False
        assert row['coarse_exploration_eligible'] is True
        assert row['condition_eligibility']['C1']['low_re_heat_share'] == {'A': 0.14, 'B': 0.42}

    # PR 4b archive frozen under max_low_re_heat_share=0.05 still passes read-only validation.
    pr4b_dir = tmp_path / 'pr4b_005_archive'
    _patch_fake_compact_batch(
        monkeypatch,
        lambda index, batch_conds, root, resume_saved: _completed_batch_result(
            batch_conds, lambda cid, c, ma, mb: {'Q_cold': 78000.0, 'dP_A': 12000.0, 'dP_B': 6000.0},
        ),
    )
    opt.run_parametric_optimization(
        conds, output_dir=pr4b_dir,
        variables=('L_dom_m', 'H_dom_m'), bounds=((0.7, 1.3), (0.35, 0.65)),
        parametric_requirements=req, method='sobol', n_init=2, n_iter=0,
        allow_low_re_corners=True, max_low_re_heat_share=0.05, workers=1,
    )
    frozen_4b = opt._fixed_parametric_input(pr4b_dir / 'optimization-input.json')
    record_4b = json.loads((pr4b_dir / 'optimization.json').read_text(encoding='utf-8'))
    assert frozen_4b['max_low_re_heat_share'] == 0.05
    space_4b = build_parametric_space(
        opt._saved_conditions(frozen_4b),
        objective_mode=frozen_4b['parametric_requirements']['objective_mode'],
        allow_low_re_corners=frozen_4b['allow_low_re_corners'],
        max_low_re_heat_share=frozen_4b['max_low_re_heat_share'],
        allow_df_speed_admission=frozen_4b['allow_df_speed_admission'],
        allow_calibration_transfer=frozen_4b['allow_calibration_transfer'],
        allow_nu_re_extrapolation=frozen_4b['allow_nu_re_extrapolation'],
        **opt._extract_space_kwargs(frozen_4b),
    )
    opt._check_saved_parametric_search(
        record_4b,
        frozen_4b,
        np.asarray(record_4b['initial_designs'], dtype=np.float64),
        int(record_4b['initial_sobol_cursor']),
        space_4b,
        validate_parametric_requirements(frozen_4b['parametric_requirements'], ('C1',)),
        pr4b_dir,
    )

    # parametric_study_arguments defaults max_low_re_heat_share to 1.0 while study_arguments (D1) keeps 0.05.
    p_args = job_mod.parametric_study_arguments(
        cfg, None, {'variables': ['L_dom_m', 'H_dom_m'], 'bounds': [[0.7, 1.3], [0.35, 0.65]]},
        {'objective_mode': 'pareto_q_dp', 'conditions': {'current': {'Q_min_W': 65000.0, 'dP_A_max_Pa': 25000.0, 'dP_B_max_Pa': 15000.0}}},
        'sobol', 2, 0, 1, 7, allow_low_re_corners=True,
    )
    assert p_args['max_low_re_heat_share'] == 1.0
    d1_args = job_mod.study_arguments(cfg, None, {}, 'sobol', 2, 0, 1, 7, None, allow_low_re_corners=True)
    assert d1_args['max_low_re_heat_share'] == 0.05


def test_non_parametric_paths_keep_5pct_low_re_default(tmp_path, monkeypatch):
    """D1 (optimization_v1), shared default, evaluate_compact_condition_batch, and resume_condition_batch stay at 0.05."""
    import inspect
    from types import SimpleNamespace
    from tm1.applications.optimization import multi_condition, multi_condition_optimizer

    assert multi_condition.DEFAULT_MAX_LOW_RE_HEAT_SHARE == 0.05
    d1_sig = inspect.signature(multi_condition_optimizer.run_multi_condition_optimization)
    assert d1_sig.parameters['max_low_re_heat_share'].default == 0.05

    compact_sig = inspect.signature(multi_condition.evaluate_compact_condition_batch)
    assert compact_sig.parameters['max_low_re_heat_share'].default == 0.05
    assert compact_sig.parameters['low_re_eligibility_cap'].default == 0.05
    assert compact_sig.parameters['include_low_re_margin'].default is False

    # _field_evidence_before_release keeps 0.05 cap by default and admits >5% only when low_re_eligibility_cap=1.0.
    outside_row = {
        'group': 'final', 'side': 'B', 'quantity': 'Re',
        'source': ['nu_raw', 'water', 'Gyroid'], 'status': 'outside_limit',
        'unit': '1', 'within_limit': False, 'captured': True, 'nonfinite': 0,
        'shape': [4, 4, 2], 'size': 32, 'low': 4, 'high': 0,
        'bounds': [90.0, 51000.0], 'allowed_bounds': [90.0, 56100.0],
        'minimum': [45.0, [0, 0, 0]], 'maximum': [500.0, [1, 1, 1]],
    }
    qual_low_re = {
        'definition': 'result_qualification_v1',
        'design': {
            'status': 'rejected', 'eligible': False, 'reasons': ['applicability'],
            'requirements': {
                'execution': True, 'convergence': True, 'physical': True,
                'applicability': False, 'metrics': True, 'model_scope': True, 'full_solve': True,
            },
        },
        'optimization': {'status': 'failed', 'passed': False, 'reasons': ['applicability'], 'deferred': []},
        'model_scope': {'passed': True, 'dimension': 3, 'mode': 'full', 'thermal_mode': 'model_h'},
        'applicability': {'passed': False, 'checks': [outside_row]},
        'experimental_validation': {'status': 'not_established'},
    }
    corner_12pct = {
        'passed': True, 'max_heat_share': 1.0, 'reasons': [],
        'sides': {'A': {'heat_share': 0.0}, 'B': {'heat_share': 0.12}},
        'outside_checks': [outside_row],
    }
    field_stub = SimpleNamespace(metadata={
        'parameters': {'df_mode': 'cfd_smooth'},
        'df_metadata': {'mode': 'cfd_smooth'},
        'applicability_evidence': {
            'version': 'applicability_evidence_v1',
            'inlet': [],
            'final': [{k: v for k, v in outside_row.items() if k != 'group'}],
        },
    })
    acc_stub = {
        'passed': True,
        'strict_passed': False,
        'nu_re_extrapolated': True,
        'extrapolation_checks': [outside_row],
        'low_re_corners': corner_12pct,
    }
    ev_default = multi_condition._field_evidence_before_release(field_stub, qual_low_re, acc_stub)
    assert ev_default['eligibility']['exploration_eligible'] is False
    assert any('5pct_cap' in r for r in ev_default['eligibility']['unapproved_rejects'])

    ev_param = multi_condition._field_evidence_before_release(
        field_stub, qual_low_re, acc_stub, low_re_eligibility_cap=1.0,
    )
    assert ev_param['eligibility']['formal_eligible'] is False
    assert ev_param['eligibility']['exploration_eligible'] is True
    assert ev_param['eligibility']['low_re_heat_share'] == {'A': 0.0, 'B': 0.12}

    # resume_condition_batch does not pass an elevated low_re_eligibility_cap (stays at 0.05 default).
    captured: dict = {}

    def spy_eval_batch(*args, **kwargs):
        captured.update(kwargs)
        return {'status': 'completed', 'conditions': [], 'results': []}

    cfg = _air_3d_config()
    src_batch = tmp_path / 'src_batch'
    src_batch.mkdir()
    (src_batch / 'batch.json').write_text(json.dumps({
        'format': 'condition_batch_v1', 'backend': 'cpp',
        'allow_low_re_corners': True, 'max_low_re_heat_share': 0.20,
        'conditions': [{'condition_id': 'C1', 'status': 'not_run'}],
    }), encoding='utf-8')
    (src_batch / 'batch-input.json').write_text(json.dumps([{
        'condition_id': 'C1', 'config': cfg.to_dict(),
        'mass_flow_A_kg_s': 0.877528, 'mass_flow_B_kg_s': 1.211560,
    }]), encoding='utf-8')
    orig_eval_batch = multi_condition._evaluate_condition_batch
    monkeypatch.setattr(multi_condition, '_evaluate_condition_batch', spy_eval_batch)
    multi_condition.resume_condition_batch(src_batch / 'batch.json', output_dir=tmp_path / 'resumed_batch')
    assert 'low_re_eligibility_cap' not in captured
    assert 'include_low_re_margin' not in captured
    assert inspect.signature(orig_eval_batch).parameters['low_re_eligibility_cap'].default == 0.05
    assert inspect.signature(orig_eval_batch).parameters['include_low_re_margin'].default is False
