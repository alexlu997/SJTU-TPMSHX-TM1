"""Unit and negative tests for shared 3D verification policy (PR 4a)."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tm1.data_types.metric_spec import full_metric_version
from tm1.postprocess import verification_policy as vp

# Independent 3D BO metric contract (never constructed by calling vp.bo_expected_metric_specs).
_INDEPENDENT_BO_3D_SPECS: dict[str, tuple[str, str]] = {
    'Q_hot_W': ('W', full_metric_version('Q_A')),
    'Q_cold_uptake_W': ('W', full_metric_version('Q_B')),
    'dP_hot_Pa': ('Pa', full_metric_version('dP_A')),
    'dP_cold_Pa': ('Pa', full_metric_version('dP_B')),
    'T_out_hot_K': ('K', full_metric_version('T_out_A')),
    'T_out_cold_K': ('K', full_metric_version('T_out_B')),
}

_WRONG_UNIT_BY_METRIC: dict[str, str] = {
    'Q_hot_W': 'W/m',
    'Q_cold_uptake_W': 'W/m',
    'dP_hot_Pa': 'kPa',
    'dP_cold_Pa': 'kPa',
    'T_out_hot_K': 'C',
    'T_out_cold_K': 'C',
}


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


def _bo_row(case_id, **kwargs) -> dict:
    if 'metric_specs' not in kwargs:
        kwargs['metric_specs'] = dict(_INDEPENDENT_BO_3D_SPECS)
    if 'grid' not in kwargs:
        kwargs['grid'] = {'Nx': 8, 'Ny': 6, 'Nz': 4}
    return _completed_row(case_id, **kwargs)


def _bo_fine_row(case_id, **kwargs) -> dict:
    if 'grid' not in kwargs:
        kwargs['grid'] = {'Nx': 16, 'Ny': 12, 'Nz': 8}
    return _bo_row(case_id, **kwargs)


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
    fine = [_bo_fine_row(1, q_hot=1000.0, q_cold=1000.0)]
    coarse = [_bo_row(1, q_hot=1009.9, q_cold=1011.1)]

    quick_cmp = vp.compare_coarse_fine_metrics(coarse, fine, mode='quick')
    assert 'mode' not in quick_cmp
    assert quick_cmp['comparable'] is True
    assert quick_cmp['within_tolerance'] is True
    assert quick_cmp['limiting_metric'] == 'Q_hot_W'
    assert quick_cmp['max_rel_diff'] == pytest.approx(0.0099, rel=1e-12)

    bo_cmp = vp.compare_coarse_fine_metrics(coarse, fine, mode='bo')
    assert bo_cmp['mode'] == 'bo'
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
    fine = [_bo_fine_row(1, q_hot=100.0, q_cold=100.0, dp_hot=1000.0, dp_cold=1000.0)]
    coarse_exact = [_bo_row(1, q_hot=101.0, q_cold=99.0, dp_hot=1010.0, dp_cold=990.0)]
    cmp_exact = vp.compare_coarse_fine_metrics(coarse_exact, fine, mode='bo')
    assert cmp_exact['comparable'] is True
    assert cmp_exact['within_tolerance'] is True
    assert cmp_exact['max_rel_diff'] == pytest.approx(0.01, rel=0.0, abs=1e-15)

    coarse_over = [_bo_row(1, q_hot=101.0, q_cold=101.0001, dp_hot=1000.0, dp_cold=1000.0)]
    cmp_over = vp.compare_coarse_fine_metrics(coarse_over, fine, mode='bo')
    assert cmp_over['comparable'] is True
    assert cmp_over['within_tolerance'] is False
    assert cmp_over['limiting_metric'] == 'Q_cold_uptake_W'


def test_non_dominant_condition_over_1pct_rejects():
    """A non-dominant condition exceeding 1% MUST reject even when the dominant condition passes."""
    fine = [
        _bo_fine_row('C1_dominant', q_hot=80_000.0, q_cold=80_000.0, dp_hot=24_000.0, id_key='condition_id'),
        _bo_fine_row('C2_nondominant', q_hot=50_000.0, q_cold=50_000.0, dp_hot=8_000.0, id_key='condition_id'),
    ]
    coarse = [
        _bo_row('C1_dominant', q_hot=80_100.0, q_cold=80_100.0, dp_hot=24_020.0, id_key='condition_id'),
        _bo_row('C2_nondominant', q_hot=50_050.0, q_cold=50_050.0, dp_hot=8_100.0, id_key='condition_id'),
    ]
    cmp_res = vp.compare_coarse_fine_metrics(coarse, fine, mode='bo', id_key='condition_id')
    assert cmp_res['comparable'] is True
    assert cmp_res['within_tolerance'] is False
    assert cmp_res['limiting_case'] == 'C2_nondominant'
    assert cmp_res['limiting_metric'] == 'dP_hot_Pa'
    assert cmp_res['max_rel_diff'] == pytest.approx(0.0125, rel=1e-12)


def test_quick_vs_bo_policy_modes_and_margin_sign_flip_coupling():
    """Quick ignores attached metric_specs and keeps exact baseline reasons; BO auto-enforces margin and grid flips."""
    coarse = [_bo_row(1, q_hot=1002.0, q_cold=1002.0, passed=True, worst_margin_norm=0.002)]
    fine_fail = [_bo_fine_row(1, q_hot=998.0, q_cold=998.0, passed=False, worst_margin_norm=-0.002)]
    c_sum = vp.summarize_stage_conditions(coarse)
    f_sum = vp.summarize_stage_conditions(fine_fail)

    # Quick baseline parity (R1-05, R2-02): exact order, NO margin_sign_flip_on_fine_grid.
    quick_cmp = vp.compare_coarse_fine_metrics(coarse, fine_fail)
    assert quick_cmp['within_tolerance'] is True
    quick_flips = vp.check_fine_grid_flips(coarse, fine_fail, c_sum, f_sum, quick_cmp)
    assert quick_flips == [
        'constraint_flip_on_fine_grid',
        'condition_constraint_flip_on_fine_grid(case=1)',
        'formal_eligibility_flip_on_fine_grid',
        'eligibility_rejected_on_fine_grid',
    ]

    # R2-02: Quick ignores attached metric_specs even when only one grid carries them.
    quick_fine_with_specs = [_completed_row(1, metric_specs=dict(_INDEPENDENT_BO_3D_SPECS))]
    quick_coarse_no_specs = [_completed_row(1)]
    quick_meta_cmp = vp.compare_coarse_fine_metrics(quick_coarse_no_specs, quick_fine_with_specs)
    assert quick_meta_cmp['comparable'] is True
    assert quick_meta_cmp['within_tolerance'] is True

    # Quick ignores extra fine condition (baseline behavior); BO rejects it.
    fine_extra = [_bo_fine_row(1), _bo_fine_row(2)]
    assert vp.compare_coarse_fine_metrics([_bo_row(1)], fine_extra, mode='quick')['comparable'] is True
    bo_extra_cmp = vp.compare_coarse_fine_metrics([_bo_row(1)], fine_extra, mode='bo')
    assert bo_extra_cmp['comparable'] is False
    assert bo_extra_cmp['within_tolerance'] is False

    # R2-02: BO check_fine_grid_flips inherits mode='bo' directly from bo_cmp without extra flags.
    bo_cmp = vp.compare_coarse_fine_metrics(coarse, fine_fail, mode='bo')
    assert bo_cmp['within_tolerance'] is True
    bo_flips = vp.check_fine_grid_flips(coarse, fine_fail, c_sum, f_sum, bo_cmp)
    assert 'constraint_flip_on_fine_grid' in bo_flips
    assert 'condition_constraint_flip_on_fine_grid(case=1)' in bo_flips
    assert 'margin_sign_flip_on_fine_grid(case=1)' in bo_flips

    # Synthetic sign-only flip with passed=True on both grids is caught automatically in BO mode.
    fine_sign_only = [_bo_fine_row(1, q_hot=998.0, q_cold=998.0, passed=True, worst_margin_norm=-1e-4)]
    bo_sign_cmp = vp.compare_coarse_fine_metrics(coarse, fine_sign_only, mode='bo')
    flips_sign = vp.check_fine_grid_flips(
        coarse, fine_sign_only, c_sum, vp.summarize_stage_conditions(fine_sign_only), bo_sign_cmp,
    )
    assert 'margin_sign_flip_on_fine_grid(case=1)' in flips_sign

    # Mode mismatch MUST raise in BOTH directions; same-mode explicit calls match defaults.
    assert vp.check_fine_grid_flips(coarse, fine_fail, c_sum, f_sum, quick_cmp, mode='quick') == quick_flips
    assert vp.check_fine_grid_flips(coarse, fine_fail, c_sum, f_sum, bo_cmp, mode='bo') == bo_flips
    with pytest.raises(ValueError, match='disagrees'):
        vp.check_fine_grid_flips(coarse, fine_fail, c_sum, f_sum, bo_cmp, mode='quick')

    # Reverse negative 1 (R3): Quick 5-metric comparison with 0.99% Q_A vs 1.11% -Q_B MUST NOT pass mode='bo'.
    c_b2 = [_bo_row(1, q_hot=1009.9, q_cold=1010.49334)]
    f_b2 = [_bo_fine_row(1, q_hot=1000.0, q_cold=999.4)]
    cs_b2 = vp.summarize_stage_conditions(c_b2)
    fs_b2 = vp.summarize_stage_conditions(f_b2)
    q_b2 = vp.compare_coarse_fine_metrics(c_b2, f_b2)
    assert 'mode' not in q_b2 and q_b2['within_tolerance'] is True
    with pytest.raises(ValueError, match='disagrees'):
        vp.check_fine_grid_flips(c_b2, f_b2, cs_b2, fs_b2, q_b2, mode='bo')
    b_b2 = vp.compare_coarse_fine_metrics(c_b2, f_b2, mode='bo')
    b_b2_flips = vp.check_fine_grid_flips(c_b2, f_b2, cs_b2, fs_b2, b_b2)
    assert len(b_b2_flips) == 1 and 'Q_cold_uptake_W' in b_b2_flips[0]
    assert vp.check_fine_grid_flips(c_b2, f_b2, cs_b2, fs_b2, b_b2, mode='bo') == b_b2_flips

    # Reverse negative 2 (R3): Quick comparison missing metric_specs MUST NOT pass mode='bo'.
    c_no_spec = [_completed_row(1, grid={'Nx': 8, 'Ny': 6, 'Nz': 4})]
    f_no_spec = [_completed_row(1, grid={'Nx': 16, 'Ny': 12, 'Nz': 8})]
    cs_ns = vp.summarize_stage_conditions(c_no_spec)
    fs_ns = vp.summarize_stage_conditions(f_no_spec)
    q_ns = vp.compare_coarse_fine_metrics(c_no_spec, f_no_spec)
    assert 'mode' not in q_ns and q_ns['within_tolerance'] is True
    with pytest.raises(ValueError, match='disagrees'):
        vp.check_fine_grid_flips(c_no_spec, f_no_spec, cs_ns, fs_ns, q_ns, mode='bo')
    b_ns = vp.compare_coarse_fine_metrics(c_no_spec, f_no_spec, mode='bo')
    assert b_ns['comparable'] is False and b_ns['within_tolerance'] is False

    with pytest.raises(TypeError):
        vp.compare_coarse_fine_metrics(coarse, fine_fail, mode='bo', require_valid_specs=False)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        vp.compare_coarse_fine_metrics(coarse, fine_fail, mode='bo', check_extra_fine_conditions=False)  # type: ignore[call-arg]


def test_r2_03_bo_metric_specs_independent_reference_catches_single_unit_version_and_missing():
    """R2-03: Independent 3D specs test catches any unit, version, or missing-metric mutation individually."""
    # Positive control built strictly from independent 3D contract (catches cold-side W -> W/m mutation).
    valid_coarse = [_bo_row(1, metric_specs=dict(_INDEPENDENT_BO_3D_SPECS))]
    valid_fine = [_bo_fine_row(1, metric_specs=dict(_INDEPENDENT_BO_3D_SPECS))]
    res_valid = vp.compare_coarse_fine_metrics(valid_coarse, valid_fine, mode='bo')
    assert res_valid['comparable'] is True
    assert res_valid['within_tolerance'] is True

    # Nonfinite metric MUST reject.
    res_nan = vp.compare_coarse_fine_metrics([_bo_row(1, q_cold=float('nan'))], valid_fine, mode='bo')
    assert res_nan['comparable'] is False
    assert res_nan['within_tolerance'] is False

    # Missing metric_specs on both grids MUST reject.
    res_omitted = vp.compare_coarse_fine_metrics([_completed_row(1)], [_completed_row(1)], mode='bo')
    assert res_omitted['comparable'] is False
    assert res_omitted['within_tolerance'] is False

    # Individually mutate unit ONLY, version ONLY, and missing key on BOTH grids for every BO metric.
    for metric_name, (good_unit, good_ver) in _INDEPENDENT_BO_3D_SPECS.items():
        wrong_unit_specs = dict(_INDEPENDENT_BO_3D_SPECS)
        wrong_unit_specs[metric_name] = (_WRONG_UNIT_BY_METRIC[metric_name], good_ver)
        res_unit = vp.compare_coarse_fine_metrics(
            [_bo_row(1, metric_specs=wrong_unit_specs)],
            [_bo_fine_row(1, metric_specs=wrong_unit_specs)],
            mode='bo',
        )
        assert res_unit['comparable'] is False and res_unit['within_tolerance'] is False, (
            f'wrong unit on {metric_name} was not rejected'
        )

        stale_ver_specs = dict(_INDEPENDENT_BO_3D_SPECS)
        stale_ver_specs[metric_name] = (good_unit, 'v0')
        res_ver = vp.compare_coarse_fine_metrics(
            [_bo_row(1, metric_specs=stale_ver_specs)],
            [_bo_fine_row(1, metric_specs=stale_ver_specs)],
            mode='bo',
        )
        assert res_ver['comparable'] is False and res_ver['within_tolerance'] is False, (
            f'stale version on {metric_name} was not rejected'
        )

        missing_key_specs = dict(_INDEPENDENT_BO_3D_SPECS)
        missing_key_specs.pop(metric_name)
        res_missing = vp.compare_coarse_fine_metrics(
            [_bo_row(1, metric_specs=missing_key_specs)],
            [_bo_fine_row(1, metric_specs=missing_key_specs)],
            mode='bo',
        )
        assert res_missing['comparable'] is False and res_missing['within_tolerance'] is False, (
            f'missing spec key {metric_name} was not rejected'
        )

    # Confirm production mapping matches independent 3D native specs directly.
    assert vp.bo_expected_metric_specs() == _INDEPENDENT_BO_3D_SPECS


def test_strict_grid_refinement_check_and_policy_caps():
    """Strict 3-axis refinement (auto-enforced in BO mode), 5% low-Re cap (PR 2a text), 1% tol cap, and high-Re block."""
    coarse = [_bo_row(1, grid={'Nx': 32, 'Ny': 16, 'Nz': 16})]
    fine_same_z = [_bo_fine_row(1, grid={'Nx': 64, 'Ny': 32, 'Nz': 16})]
    cmp_ok = vp.compare_coarse_fine_metrics(coarse, fine_same_z, mode='bo')
    flips = vp.check_fine_grid_flips(
        coarse, fine_same_z,
        vp.summarize_stage_conditions(coarse),
        vp.summarize_stage_conditions(fine_same_z),
        cmp_ok,
    )
    assert 'grid_not_strictly_refined(case=1)' in flips

    with pytest.raises(ValueError, match='strictly refine'):
        vp.validate_strict_refinement((32, 16, 16), (64, 32, 16))
    vp.validate_strict_refinement((32, 16, 16), (64, 32, 32))

    with pytest.raises(ValueError, match='PR 2a recommendation cap'):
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
