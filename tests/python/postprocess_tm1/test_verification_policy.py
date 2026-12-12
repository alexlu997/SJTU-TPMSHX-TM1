"""Unit and negative tests for shared 3D verification policy (PR 4a)."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tm1.postprocess import verification_policy as vp


def _completed_row(
    case_id,
    *,
    q_hot: float = 1000.0,
    q_cold: float = 1000.0,
    dp_hot: float = 5000.0,
    dp_cold: float = 2000.0,
    t_out_hot: float = 330.0,
    t_out_cold: float = 380.0,
    passed: bool = True,
    worst_margin_norm: float = 0.15,
    formal: bool = True,
    exploration: bool = False,
    design_eligible: bool = True,
    drag_sources: dict | None = None,
    grid: dict | None = None,
    id_key: str = 'case',
    metric_specs: dict | None = None,
) -> dict:
    row: dict = {
        id_key: case_id,
        'status': 'completed',
        'metrics': {
            'Q_hot_W': q_hot,
            'Q_cold_uptake_W': q_cold,
            'dP_hot_Pa': dp_hot,
            'dP_cold_Pa': dp_cold,
            'T_out_hot_K': t_out_hot,
            'T_out_cold_K': t_out_cold,
        },
        'constraints': {
            'passed': passed,
            'worst_margin_norm': worst_margin_norm,
        },
        'eligibility': {
            'design_eligible': design_eligible,
            'strict_optimization_passed': formal,
            'research_admitted': formal or exploration,
            'formal_eligible': formal,
            'exploration_eligible': exploration,
            'exceptions_used': [] if formal else (['size_transfer'] if exploration else []),
            'transfer_flags': [] if formal else (['A:size_transfer'] if exploration else []),
            'transfer_sources': [],
            'extrapolation_flags': [],
            'unapproved_rejects': [],
            'low_re_heat_share': {'A': 0.0, 'B': 0.0},
            'drag_sources': drag_sources if drag_sources is not None else {
                'A': {'mode': 'cfd_smooth', 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
                'B': {'mode': 'cfd_smooth', 'campaign': 'water-sco2-cfd-fixed-v2', 'scope': 'CFD-smooth-wall'},
            },
        },
    }
    if grid is not None:
        row['grid'] = grid
    if metric_specs is not None:
        row['metric_specs'] = metric_specs
    return row


def test_verification_policy_has_no_design_gui_or_bo_imports():
    """verification_policy.py depends only on postprocess evidence and model configs."""
    src_path = Path(vp.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding='utf-8'))
    forbidden_prefixes = (
        'tm1.applications',
        'PySide6',
        'PyQt6',
        'torch',
        'botorch',
        'gpytorch',
        'tm1.solvers',
        'tm1.preprocess',
    )
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    for mod in imported:
        assert not any(mod == bad or mod.startswith(bad + '.') for bad in forbidden_prefixes), (
            f'forbidden dependency in verification_policy.py: {mod}'
        )


def test_b2_heat_counterexample_0p99_vs_1p11_rejects_bo_and_keeps_quick_unchanged():
    """B2 counterexample: Q_A diff 0.99% passes Quick, but -Q_B diff 1.11% MUST reject BO."""
    fine = [_completed_row(1, q_hot=1000.0, q_cold=1000.0)]
    coarse = [_completed_row(1, q_hot=1009.9, q_cold=1011.1)]

    quick_cmp = vp.compare_coarse_fine_metrics(coarse, fine, include_cold_heat=False)
    assert quick_cmp['comparable'] is True
    assert quick_cmp['within_tolerance'] is True
    assert quick_cmp['limiting_metric'] == 'Q_hot_W'
    assert quick_cmp['max_rel_diff'] == pytest.approx(0.0099, rel=1e-12)

    bo_cmp = vp.compare_coarse_fine_metrics(coarse, fine, include_cold_heat=True)
    assert bo_cmp['comparable'] is True
    assert bo_cmp['within_tolerance'] is False
    assert bo_cmp['limiting_metric'] == 'Q_cold_uptake_W'
    assert bo_cmp['max_rel_diff'] == pytest.approx(0.0111, rel=1e-12)
    assert bo_cmp['per_case'][0]['heat_max_rel_diff'] == pytest.approx(0.0111, rel=1e-12)

    c_sum = vp.summarize_stage_conditions(coarse)
    f_sum = vp.summarize_stage_conditions(fine)
    flips = vp.check_fine_grid_flips(coarse, fine, c_sum, f_sum, bo_cmp, fine_metric_tol=0.01)
    assert any('fine_grid_diff_exceeds_1pct' in reason and 'Q_cold_uptake_W' in reason for reason in flips)


def test_fine_metric_tolerance_exact_1pct_passes_and_just_over_rejects():
    """Exactly 1.000% passes (<= 0.01); just over 1% rejects."""
    fine = [_completed_row(1, q_hot=100.0, q_cold=100.0, dp_hot=1000.0, dp_cold=1000.0)]
    coarse_exact = [_completed_row(1, q_hot=101.0, q_cold=99.0, dp_hot=1010.0, dp_cold=990.0)]
    cmp_exact = vp.compare_coarse_fine_metrics(coarse_exact, fine, include_cold_heat=True)
    assert cmp_exact['comparable'] is True
    assert cmp_exact['within_tolerance'] is True
    assert cmp_exact['max_rel_diff'] == pytest.approx(0.01, rel=0.0, abs=1e-15)

    coarse_over = [_completed_row(1, q_hot=101.0, q_cold=101.0001, dp_hot=1000.0, dp_cold=1000.0)]
    cmp_over = vp.compare_coarse_fine_metrics(coarse_over, fine, include_cold_heat=True)
    assert cmp_over['comparable'] is True
    assert cmp_over['within_tolerance'] is False
    assert cmp_over['limiting_metric'] == 'Q_cold_uptake_W'


def test_non_dominant_condition_over_1pct_rejects():
    """A non-dominant condition exceeding 1% MUST reject even when the dominant condition passes."""
    fine = [
        _completed_row('C1_dominant', q_hot=80_000.0, q_cold=80_000.0, dp_hot=24_000.0, id_key='condition_id'),
        _completed_row('C2_nondominant', q_hot=50_000.0, q_cold=50_000.0, dp_hot=8_000.0, id_key='condition_id'),
    ]
    coarse = [
        _completed_row('C1_dominant', q_hot=80_100.0, q_cold=80_100.0, dp_hot=24_020.0, id_key='condition_id'),
        _completed_row('C2_nondominant', q_hot=50_050.0, q_cold=50_050.0, dp_hot=8_100.0, id_key='condition_id'),
    ]
    cmp_res = vp.compare_coarse_fine_metrics(
        coarse, fine, include_cold_heat=True, id_key='condition_id',
    )
    assert cmp_res['comparable'] is True
    assert cmp_res['within_tolerance'] is False
    assert cmp_res['limiting_case'] == 'C2_nondominant'
    assert cmp_res['limiting_metric'] == 'dP_hot_Pa'
    assert cmp_res['max_rel_diff'] == pytest.approx(0.0125, rel=1e-12)


def test_margin_sign_flip_triggers_fine_grid_flip():
    """Both constraint pass/fail flips and explicit worst_margin_norm sign flips MUST reject."""
    coarse = [_completed_row(1, passed=True, worst_margin_norm=0.002)]
    fine_fail = [_completed_row(1, passed=False, worst_margin_norm=-0.002)]
    cmp_ok = vp.compare_coarse_fine_metrics(coarse, fine_fail, include_cold_heat=True)
    assert cmp_ok['within_tolerance'] is True

    flips = vp.check_fine_grid_flips(
        coarse, fine_fail,
        vp.summarize_stage_conditions(coarse),
        vp.summarize_stage_conditions(fine_fail),
        cmp_ok,
    )
    assert 'constraint_flip_on_fine_grid' in flips
    assert 'condition_constraint_flip_on_fine_grid(case=1)' in flips
    assert 'margin_sign_flip_on_fine_grid(case=1)' in flips

    # Even if passed were kept True synthetically, a margin sign flip from >=0 to <0 still triggers.
    fine_sign_only = [_completed_row(1, passed=True, worst_margin_norm=-1e-4)]
    flips_sign = vp.check_fine_grid_flips(
        coarse, fine_sign_only,
        vp.summarize_stage_conditions(coarse),
        vp.summarize_stage_conditions(fine_sign_only),
        cmp_ok,
    )
    assert 'margin_sign_flip_on_fine_grid(case=1)' in flips_sign


def test_compare_rejects_nonfinite_extra_condition_and_spec_mismatch():
    """Nonfinite metrics, extra fine conditions, and unit/version mismatches fail comparison."""
    fine = [_completed_row(1)]
    coarse_nan = [_completed_row(1, q_cold=float('nan'))]
    res_nan = vp.compare_coarse_fine_metrics(coarse_nan, fine, include_cold_heat=True)
    assert res_nan['comparable'] is False
    assert res_nan['within_tolerance'] is False

    fine_extra = [_completed_row(1), _completed_row(2)]
    res_extra = vp.compare_coarse_fine_metrics([_completed_row(1)], fine_extra, include_cold_heat=True)
    assert res_extra['comparable'] is False
    assert res_extra['within_tolerance'] is False

    coarse_spec = [_completed_row(1, metric_specs={'Q_hot_W': ('W', 'v1')})]
    fine_spec = [_completed_row(1, metric_specs={'Q_hot_W': ('W/m', 'v1')})]
    res_spec = vp.compare_coarse_fine_metrics(coarse_spec, fine_spec, include_cold_heat=True)
    assert res_spec['comparable'] is False
    assert res_spec['within_tolerance'] is False


def test_strict_grid_refinement_check_and_policy_caps():
    """Strict 3-axis refinement, 5% low-Re cap, 1% tol cap, and high-Re block are enforced."""
    coarse = [_completed_row(1, grid={'Nx': 32, 'Ny': 16, 'Nz': 16})]
    fine_same_z = [_completed_row(1, grid={'Nx': 64, 'Ny': 32, 'Nz': 16})]
    cmp_ok = vp.compare_coarse_fine_metrics(coarse, fine_same_z, include_cold_heat=True)
    flips = vp.check_fine_grid_flips(
        coarse, fine_same_z,
        vp.summarize_stage_conditions(coarse),
        vp.summarize_stage_conditions(fine_same_z),
        cmp_ok,
        require_strict_grid_refinement=True,
    )
    assert 'grid_not_strictly_refined(case=1)' in flips

    with pytest.raises(ValueError, match='strictly refine'):
        vp.validate_strict_refinement((32, 16, 16), (64, 32, 16))
    vp.validate_strict_refinement((32, 16, 16), (64, 32, 32))

    with pytest.raises(ValueError, match='5%'):
        vp.validate_low_re_corner_policy(True, 0.051)
    with pytest.raises(ValueError, match='forbidden'):
        vp.validate_parametric_research_policy(True, 0.05, allow_nu_re_extrapolation=True)
    with pytest.raises(ValueError, match='fine_metric_tol'):
        vp.validate_fine_metric_tol(0.0101)
    with pytest.raises(ValueError, match='fine_metric_tol'):
        vp.validate_fine_metric_tol(True)  # type: ignore[arg-type]

    policy = vp.validate_parametric_research_policy(
        True, 0.05, allow_df_speed_admission=True, allow_calibration_transfer=True,
    )
    assert policy['allow_nu_re_extrapolation'] is False
    assert policy['max_low_re_heat_share'] == 0.05


def test_per_side_drag_source_mismatch_rejects_different_real_rules():
    """Different real drag rules on the same side fail single-basis consistency."""
    row_hx = _completed_row(
        1,
        drag_sources={
            'A': {'mode': 'experimental', 'campaign': 'shanghai-air-straight-3d-20260401-v2', 'scope': 'HX-effective'},
            'B': {'mode': 'experimental', 'campaign': 'water-air-hx-7-6', 'scope': 'HX-effective'},
        },
    )
    row_specimen = _completed_row(
        2,
        drag_sources={
            'A': {'mode': 'experimental', 'campaign': 'air-specimen-friction', 'scope': 'core-calibrated'},
            'B': {'mode': 'experimental', 'campaign': 'water-air-hx-7-6', 'scope': 'HX-effective'},
        },
    )
    _, _, consistent, sigs = vp.collect_per_side_drag_sources([row_hx, row_specimen])
    assert consistent is False
    assert len(sigs) == 2

    summary = vp.summarize_stage_conditions([row_hx, row_specimen])
    assert summary['formal_eligible'] is False
    assert summary['exploration_eligible'] is False
    assert any('mixed_drag_source_within_candidate' in r for r in summary['unapproved_rejects'])
