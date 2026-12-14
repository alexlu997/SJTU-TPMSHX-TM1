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

    default_param = vp.validate_parametric_research_policy(True)
    assert default_param['max_low_re_heat_share'] == 1.0
    assert vp.PARAMETRIC_MAX_LOW_RE_HEAT_SHARE == 1.0
    assert vp.MAX_APPROVED_LOW_RE_HEAT_SHARE == 0.05
    for bad_share in (-0.01, 1.01, float('nan'), float('inf'), True):
        with pytest.raises(ValueError, match='fraction from 0 to 1'):
            vp.validate_parametric_research_policy(True, bad_share)  # type: ignore[arg-type]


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


def test_parametric_low_re_uncapped_eligibility_and_shared_5pct_default():
    """Parametric cap=1.0 admits low-Re > 5% to exploration only; default cap stays 0.05."""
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
    corner_uncapped = {
        'passed': True, 'max_heat_share': 1.0, 'reasons': [],
        'sides': {'A': {'heat_share': 0.14}, 'B': {'heat_share': 0.42}},
        'outside_checks': [{
            'group': 'final', 'side': 'B', 'quantity': 'Re',
            'source': ['nu_raw', 'water', 'Gyroid'], 'status': 'outside_limit',
        }],
    }
    acceptance_uncapped = {'passed': True, 'strict_passed': False, 'low_re_corners': corner_uncapped}

    # Default 4-arg call keeps the 5% cap (Quick Design and non-parametric callers).
    el_default = vp.detect_transfer_and_extrapolation_flags({}, qual_low_re, claims_low_re, acceptance_uncapped)
    assert el_default['formal_eligible'] is False
    assert el_default['exploration_eligible'] is False
    assert any('5pct_cap' in r for r in el_default['unapproved_rejects'])
    assert el_default['low_re_heat_share'] == {'A': 0.14, 'B': 0.42}

    # Explicit parametric cap=1.0 admits low-Re > 5% into exploration only (never formal) and records both sides.
    el_param = vp.detect_transfer_and_extrapolation_flags(
        {}, qual_low_re, claims_low_re, acceptance_uncapped, max_low_re_heat_share_cap=1.0,
    )
    assert el_param['formal_eligible'] is False
    assert el_param['exploration_eligible'] is True
    assert el_param['exceptions_used'] == ['low_re_corners']
    assert el_param['unapproved_rejects'] == []
    assert el_param['low_re_heat_share'] == {'A': 0.14, 'B': 0.42}

    # Even with cap=1.0, failed corner (high-Re), inlet checks, or tampered share > max_heat_share stay rejected.
    corner_failed = {**corner_uncapped, 'passed': False, 'reasons': ['final B nu_raw/water/Gyroid outside the permitted range']}
    el_high_re = vp.detect_transfer_and_extrapolation_flags(
        {}, qual_low_re, claims_low_re, {'passed': False, 'strict_passed': False, 'low_re_corners': corner_failed},
        max_low_re_heat_share_cap=1.0,
    )
    assert el_high_re['formal_eligible'] is False
    assert el_high_re['exploration_eligible'] is False

    corner_inlet = {
        **corner_uncapped,
        'outside_checks': [{
            'group': 'inlet', 'side': 'B', 'quantity': 'Re',
            'source': ['nu', 'water', 'Gyroid'], 'status': 'outside_limit',
        }],
    }
    el_inlet = vp.detect_transfer_and_extrapolation_flags(
        {}, qual_low_re, claims_low_re, {'passed': True, 'strict_passed': False, 'low_re_corners': corner_inlet},
        max_low_re_heat_share_cap=1.0,
    )
    assert el_inlet['exploration_eligible'] is False

    corner_over_limit = {**corner_uncapped, 'max_heat_share': 0.05}
    el_over_limit = vp.detect_transfer_and_extrapolation_flags(
        {}, qual_low_re, claims_low_re, {'passed': True, 'strict_passed': False, 'low_re_corners': corner_over_limit},
        max_low_re_heat_share_cap=1.0,
    )
    assert el_over_limit['exploration_eligible'] is False
    assert any('exceeds_limit' in r for r in el_over_limit['unapproved_rejects'])

    for bad_cap in (-0.01, 1.01, float('nan'), True):
        with pytest.raises(ValueError, match='max_low_re_heat_share_cap'):
            vp.detect_transfer_and_extrapolation_flags(
                {}, qual_low_re, claims_low_re, acceptance_uncapped, max_low_re_heat_share_cap=bad_cap,  # type: ignore[arg-type]
            )


def test_corner_heat_share_clamps_pairwise_sum_1ulp_overshoot_and_keeps_guards():
    """corner_heat_share clamps IEEE-754 1-ULP pairwise overshoot to 1.0 while keeping Re/h_v/high-Re/inlet checks."""
    from types import SimpleNamespace
    import numpy as np
    from tm1.model_configs.model_parameters import load_model_parameters
    from tm1.physical_models.fluid_props import get
    from tm1.physical_models.tpms_calc import nu_re_window
    from tm1.postprocess import research_admission as ra

    assert ra.DEFAULT_MAX_LOW_RE_HEAT_SHARE == 0.05

    # Construct a deterministic 3D field where all non-zero-heat cells have Re < 90 and a few zero-heat cells
    # have Re >= 90 so raw float(np.sum(heat[below])) / float(np.sum(heat)) > 1.0 by 1 ULP in NumPy.
    shape = (50, 10, 10)
    n_cells = int(np.prod(shape))
    dx = np.full(shape[0], 0.002, dtype=np.float64)
    dy = np.full(shape[1], 0.002, dtype=np.float64)
    dz = np.full(shape[2], 0.002, dtype=np.float64)
    volume = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]

    rho, mu, k, cp = 996.0, 8.5e-4, 0.61, 4180.0
    d_h = 0.004
    a_0 = 800.0
    l_cell_m = 0.007
    lower_w, upper_w = nu_re_window('water')
    lower_a, upper_a = nu_re_window('air')

    # Find deterministic seed that reproduces raw ratio > 1.0.
    rng = np.random.default_rng(42)
    u_b = np.full(shape, 0.005, dtype=np.float64)  # Re ~ 23.4 < 90
    v_b = np.zeros(shape, dtype=np.float64)
    w_b = np.zeros(shape, dtype=np.float64)
    ts = np.full(shape, 320.0, dtype=np.float64)

    u_hi = 0.05  # Re ~ 234 >= 90
    re_low = rho * (0.005 + 1e-12) * d_h / mu
    re_hi = rho * (u_hi + 1e-12) * d_h / mu
    nu_low = float(get('water').nu('Gyroid', np.array([re_low]), None, l_cell_m * 1000.0, d_h * 1000.0, cp * mu / k)[0])
    hv_low = a_0 * max(nu_low, load_model_parameters()['nu']['laminar_floor']) * k / d_h
    nu_hi = float(get('water').nu('Gyroid', np.array([re_hi]), None, l_cell_m * 1000.0, d_h * 1000.0, cp * mu / k)[0])
    hv_hi = a_0 * max(nu_hi, load_model_parameters()['nu']['laminar_floor']) * k / d_h

    found = False
    for _ in range(200):
        raw_dt = rng.uniform(0.5, 12.0, size=n_cells)
        hi_idx = rng.integers(0, n_cells, size=10)
        below_flat = np.ones(n_cells, dtype=bool)
        below_flat[hi_idx] = False
        raw_dt[hi_idx] = 0.0
        # Evaluate overshoot on the stored Ts - Tb field (after IEEE-754 subtraction rounding).
        tb_flat = 320.0 - raw_dt
        stored_dt = 320.0 - tb_flat
        hv_flat = np.where(below_flat, hv_low, hv_hi)
        heat_flat = np.abs(hv_flat * stored_dt * volume.ravel())
        raw_ratio = float(np.sum(heat_flat[below_flat])) / float(np.sum(heat_flat))
        if raw_ratio > 1.0:
            found = True
            break
    assert found, 'test failed to reproduce NumPy pairwise-sum 1-ULP overshoot on stored Ts - Tb'

    below_3d = below_flat.reshape(shape)
    u_b = np.where(below_3d, 0.005, u_hi)
    hv_b = np.where(below_3d, hv_low, hv_hi)
    tb = tb_flat.reshape(shape)
    heat_stored = np.abs(hv_b * (ts - tb) * volume)
    assert float(np.sum(heat_stored[below_3d])) / float(np.sum(heat_stored)) > 1.0

    # Side A: air fully within [400, 17600] (no low-Re cells).
    rho_a, mu_a, k_a, cp_a = 1.1, 2.0e-5, 0.03, 1010.0
    u_a = np.full(shape, 10.0, dtype=np.float64)
    re_a_val = rho_a * (10.0 + 1e-12) * d_h / mu_a
    nu_a = float(get('air').nu('Gyroid', np.array([re_a_val]), None, l_cell_m * 1000.0, d_h * 1000.0, cp_a * mu_a / k_a)[0])
    hv_a = np.full(shape, a_0 * max(nu_a, load_model_parameters()['nu']['laminar_floor']) * k_a / d_h, dtype=np.float64)
    ta = np.full(shape, 360.0, dtype=np.float64)

    re_b_arr = rho * (np.sqrt(u_b * u_b) + 1e-12) * d_h / mu
    checks = {
        'inlet': [
            {'side': 'A', 'source': ['nu', 'air', 'Gyroid'], 'quantity': 'Re', 'captured': True},
            {'side': 'B', 'source': ['nu', 'water', 'Gyroid'], 'quantity': 'Re', 'captured': True},
        ],
        'final': [
            {
                'side': 'A', 'source': ['nu_raw', 'air', 'Gyroid'], 'quantity': 'Re', 'captured': True,
                'nonfinite': False, 'bounds': [lower_a, upper_a], 'shape': list(shape), 'size': n_cells,
                'low': 0, 'high': 0, 'minimum': [float(re_a_val)], 'maximum': [float(re_a_val)],
            },
            {
                'side': 'B', 'source': ['nu_raw', 'water', 'Gyroid'], 'quantity': 'Re', 'captured': True,
                'nonfinite': False, 'bounds': [lower_w, upper_w], 'shape': list(shape), 'size': n_cells,
                'low': int(np.count_nonzero(re_b_arr < lower_w)),
                'high': 0,
                'minimum': [float(re_b_arr.min())], 'maximum': [float(re_b_arr.max())],
            },
        ],
    }
    field = SimpleNamespace(
        grid={'dimension': 3, 'dx': dx, 'dy': dy, 'dz': dz},
        metadata={
            'parameters': {
                'fluid_type_A': 'air', 'fluid_type_B': 'water', 'tpms_type': 'Gyroid',
                'delta_levelset': 0.0, 'continuous_field': False,
                'thermal_geometry': {'uniform': {'D_h': d_h, 'A_0': a_0}},
                'prepared': {
                    'properties': {
                        'A': {'rho': rho_a, 'mu': mu_a, 'k': k_a, 'cp': cp_a},
                        'B': {'rho': rho, 'mu': mu, 'k': k, 'cp': cp},
                    },
                },
            },
            'design_fields': {'L_field_m': np.array(l_cell_m)},
        },
        fields={
            'ucA': u_a, 'vcA': v_b, 'wcA': w_b, 'h_vA': hv_a, 'Ta': ta,
            'ucB': u_b, 'vcB': v_b, 'wcB': w_b, 'h_vB': hv_b, 'Tb': tb,
            'Ts': ts,
        },
    )

    res_b = ra.corner_heat_share(field, 'B', checks, volume)
    assert res_b['heat_share'] == 1.0
    assert res_b['cells_below'] == int(np.count_nonzero(below_3d))

    # low_re_corner_admission passes at limit=1.0 even with raw 1-ULP overshoot.
    qual = {
        'design': {'eligible': False},
        'optimization': {'passed': False, 'reasons': ['applicability']},
        'model_scope': {'passed': True},
    }
    outside_low = [{
        'group': 'final', 'side': 'B', 'status': 'outside_limit', 'constraint': 'parameter',
        'quantity': 'Re', 'source': ['nu_raw', 'water', 'Gyroid'],
        'minimum': [float(re_b_arr.min())], 'maximum': [float(re_b_arr.max())],
        'allowed_bounds': [lower_w, upper_w],
    }]
    adm_ok = ra.low_re_corner_admission(field, qual, {'missing': False, 'checks': checks}, outside_low, 1.0)
    assert adm_ok['passed'] is True
    assert adm_ok['sides']['A']['heat_share'] == 0.0
    assert adm_ok['sides']['B']['heat_share'] == 1.0

    # High-Re and inlet-window violations stay rejected even at limit=1.0.
    outside_high = [{**outside_low[0], 'maximum': [upper_w + 10.0]}]
    adm_high = ra.low_re_corner_admission(field, qual, {'missing': False, 'checks': checks}, outside_high, 1.0)
    assert adm_high['passed'] is False
    outside_inlet = [{**outside_low[0], 'group': 'inlet'}]
    adm_inlet = ra.low_re_corner_admission(field, qual, {'missing': False, 'checks': checks}, outside_inlet, 1.0)
    assert adm_inlet['passed'] is False

    # Corrupted saved h_v still fails corner_heat_share evidence check.
    bad_hv_field = SimpleNamespace(grid=field.grid, metadata=field.metadata, fields={**field.fields, 'h_vB': hv_b * 1.05})
    with pytest.raises(ValueError, match='saved h_v differs'):
        ra.corner_heat_share(bad_hv_field, 'B', checks, volume)


def test_shared_4arg_detect_flags_preserves_custom_small_limit_failure_dict():
    """Shared 4-arg detect_transfer_and_extrapolation_flags matches exact failure output for custom limit < 0.05."""
    outside_row = {
        'group': 'final', 'side': 'B', 'quantity': 'Re',
        'source': ['nu_raw', 'water', 'Gyroid'], 'status': 'outside_limit',
        'within_limit': False, 'extrapolated': True,
    }
    qual = {
        'design': {
            'eligible': False, 'status': 'rejected', 'reasons': ['applicability'],
            'requirements': {'execution': True, 'convergence': True, 'physical': True, 'applicability': False},
        },
        'optimization': {'passed': False, 'status': 'failed', 'reasons': ['applicability'], 'deferred': []},
        'model_scope': {'passed': True},
    }
    claims = {'extrapolated': True, 'ranges': [outside_row]}
    failed_corner = {
        'passed': False,
        'max_heat_share': 0.025,
        'reasons': ['B: low Re heat share exceeds the limit'],
        'sides': {'A': {'heat_share': 0.0}, 'B': {'heat_share': 0.03}},
        'outside_checks': [outside_row],
    }
    res = vp.detect_transfer_and_extrapolation_flags(
        {},
        qual,
        claims,
        {'passed': False, 'strict_passed': False, 'low_re_corners': failed_corner},
    )
    assert res == {
        'design_eligible': False,
        'strict_optimization_passed': False,
        'research_admitted': False,
        'formal_eligible': False,
        'exploration_eligible': False,
        'exceptions_used': [],
        'transfer_flags': [],
        'transfer_sources': [],
        'extrapolation_flags': ['final:B:nu_raw/water/Gyroid:outside_limit'],
        'unapproved_rejects': [
            'design_reject:applicability',
            'optimization_reject:applicability',
            'B: low Re heat share exceeds the limit',
            'unapproved_extrapolation:final:B:nu_raw/water/Gyroid:outside_limit',
        ],
        'low_re_heat_share': {'A': 0.0, 'B': 0.03},
        'drag_sources': {},
    }

    # A tampered passed=True record with share > max_heat_share (< 0.05) still triggers exceeds_limit rejection.
    tampered = vp.detect_transfer_and_extrapolation_flags(
        {},
        qual,
        claims,
        {'passed': True, 'strict_passed': False, 'low_re_corners': {**failed_corner, 'passed': True, 'reasons': []}},
    )
    assert tampered['exploration_eligible'] is False
    assert 'B:low_re_heat_share_exceeds_limit(0.03000>0.02500)' in tampered['unapproved_rejects']


def test_parametric_low_re_within_margin_tracking_and_guards():
    """Parametric low-Re checks cover the lower 10% margin band (exploration only) without loosening other guards."""
    from dataclasses import replace
    import math
    import numpy as np
    from tm1.applications.optimization import multi_condition as mc
    from tm1.applications.optimization.parametric_optimizer import _summarize_coarse_qualification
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

    def _build_field(
        re_a0: float,
        re_b0: float,
        *,
        fluid_a: str = 'air',
        fluid_b: str = 'water',
        re_a_rest: float | None = None,
        re_b_rest: float | None = None,
        inlet_re_a: float | None = None,
        extra_final_rows: tuple[dict, ...] = (),
        corrupt_hv_side: str | None = None,
        drop_field: str | None = None,
    ):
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
            # Align cell (0,0,0) velocity within +/-2 ULPs so reconstructed Re matches target bit-for-bit at ULP boundaries.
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
            hv_arr = a_0 * np.maximum(nu_arr, laminar_floor) * p['k'] / d_h
            if corrupt_hv_side == side:
                hv_arr = hv_arr * 1.05
            fields['h_v' + side] = hv_arr
            t_arr = np.full(shape, 320.0 if fl == 'water' else 350.0, dtype=np.float64)
            if fl == 'water':
                t_arr[0, 0, 0] = 285.0
            fields['T' + side.lower()] = t_arr
        if drop_field is not None:
            del fields[drop_field]

        inlet_rows = []
        final_rows = []
        for side in ('A', 'B'):
            fl = fluids[side]
            lo, hi = nu_re_window(fl)
            re_in = (inlet_re_a if (side == 'A' and inlet_re_a is not None) else (1000.0 if fl == 'air' else 500.0))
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
        final_rows.extend(extra_final_rows)

        meta = mutable_data(field.metadata)
        meta['execution_record']['sides'] = {
            side: {'fluid': fluids[side], 'solved': True} for side in ('A', 'B')
        }
        meta['applicability_evidence'] = {
            'version': 'applicability_evidence_v1',
            'inlet_recorded': True,
            'inlet': inlet_rows,
            'final': final_rows,
            'scope_notes': ['range membership is not experimental validation'],
            'required': [
                {'group': 'final', 'side': side, 'source': ['nu_raw', fluids[side], 'Gyroid']}
                for side in ('A', 'B')
            ],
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
        return cid, field, perf

    def _run_pipeline(cid, field, perf, *, corner_limit=1.0, cap=1.0, include_margin=True):
        accs: dict = {}
        quals: dict = {}
        err = None
        try:
            mc._condition_metrics(
                [(cid, field, perf)], (cid,), 'candidate',
                acceptances=accs, qualifications=quals,
                corner_limit=corner_limit, include_low_re_margin=include_margin,
            )
        except ValueError as exc:
            err = exc
        ev = mc._field_evidence_before_release(
            field, quals[cid], accs.get(cid),
            low_re_eligibility_cap=cap, include_low_re_margin=include_margin,
        )
        coarse_formal, coarse_expl = _summarize_coarse_qualification({cid: ev['eligibility']}, (cid,))
        return err, accs.get(cid), ev['eligibility'], (coarse_formal, coarse_expl)

    # 1. All 5 matrix cases pass research admission, record both shares, and enter exploration track only.
    matrix_cases = [
        (500.0, 85.0, True, 0.0, 0.0979655553418237),
        (500.0, 70.0, False, 0.0, 0.087466),
        (380.0, 70.0, False, 0.020917, 0.087466),
        (350.0, 85.0, False, 0.019627, 0.0979655553418237),
        (350.0, 70.0, False, 0.019627, 0.087466),
    ]
    for re_a0, re_b0, expect_strict, exp_a, exp_b in matrix_cases:
        cid, field, perf = _build_field(re_a0, re_b0)
        err, acc, elig, summary = _run_pipeline(cid, field, perf)
        assert err is None, f'unexpected rejection for ({re_a0}, {re_b0}): {err}'
        assert acc is not None and acc['passed'] is True
        assert acc['strict_passed'] is expect_strict
        assert elig['design_eligible'] is expect_strict
        assert elig['formal_eligible'] is False
        assert elig['exploration_eligible'] is True
        assert elig['unapproved_rejects'] == []
        assert 'low_re_corners' in elig['exceptions_used']
        assert elig['low_re_heat_share']['A'] == pytest.approx(exp_a, abs=1e-4)
        assert elig['low_re_heat_share']['B'] == pytest.approx(exp_b, abs=1e-4)
        assert summary == (False, True)

    # 2. Swapped fluid sides (A=water at Re=85, B=air at Re=500).
    cid, field, perf = _build_field(85.0, 500.0, fluid_a='water', fluid_b='air')
    err, acc, elig, _ = _run_pipeline(cid, field, perf)
    assert err is None and acc is not None and acc['strict_passed'] is True
    assert elig['formal_eligible'] is False and elig['exploration_eligible'] is True
    assert elig['low_re_heat_share']['A'] == pytest.approx(0.0979655553418237, abs=1e-4)
    assert elig['low_re_heat_share']['B'] == 0.0

    # 3. Corrupted h_v or missing velocity field on lower-margin row (strict=True) must fail.
    for kw in ({'corrupt_hv_side': 'B'}, {'drop_field': 'ucB'}):
        cid, field, perf = _build_field(500.0, 85.0, **kw)
        err, acc, elig, _ = _run_pipeline(cid, field, perf)
        assert err is not None and 'optimization qualification failed' in str(err)
        assert acc is not None and acc['passed'] is False and acc['strict_passed'] is True
        assert elig['formal_eligible'] is False and elig['exploration_eligible'] is False

    # 4. Explicit lower cap (0.05) rejects B=85 (share ~0.098 > 0.05) even though strict=True.
    cid, field, perf = _build_field(500.0, 85.0)
    err, acc, elig, _ = _run_pipeline(cid, field, perf, corner_limit=0.05, cap=0.05)
    assert err is not None and 'exceeds the limit' in str(err)
    assert acc is not None and acc['passed'] is False and acc['strict_passed'] is True
    assert elig['formal_eligible'] is False and elig['exploration_eligible'] is False
    assert elig['low_re_heat_share']['B'] == pytest.approx(0.0979655553418237, abs=1e-4)

    # 5. High-Re within_margin (A=16500 in (16000, 17600]) must stay rejected, with or without B=85.
    for re_b0 in (110.0, 85.0):
        cid, field, perf = _build_field(16500.0, re_b0)
        _, _, elig, summary = _run_pipeline(cid, field, perf)
        assert elig['formal_eligible'] is False
        assert elig['exploration_eligible'] is False
        assert any('final:A:nu_raw/air/Gyroid:within_margin' in r for r in elig['unapproved_rejects'])
        assert summary == (False, False)

    # 6. Inlet within_margin (inlet A Re=380 in [360, 400)) must stay rejected even with B=85.
    cid, field, perf = _build_field(500.0, 85.0, inlet_re_a=380.0)
    _, _, elig, _ = _run_pipeline(cid, field, perf)
    assert elig['formal_eligible'] is False
    assert elig['exploration_eligible'] is False
    assert any('inlet:A:nu/air/Gyroid:within_margin' in r for r in elig['unapproved_rejects'])

    # 7. Non-Nu property within_margin row must stay rejected even with B=85.
    prop_margin_row = {
        'captured': True, 'side': 'A', 'stage': 'main', 'layout': 'cell',
        'source': ['property', 'air', 'table'],
        'quantity': 'T', 'unit': 'K', 'shape': [2, 2, 2], 'bounds': [300.0, 450.0],
        'minimum': [295.0, [0, 0, 0]], 'maximum': [365.0, [0, 0, 0]],
        'low': 1, 'high': 0, 'size': 8, 'nonfinite': 0,
    }
    cid, field, perf = _build_field(500.0, 85.0, extra_final_rows=(prop_margin_row,))
    _, _, elig, _ = _run_pipeline(cid, field, perf)
    assert elig['formal_eligible'] is False
    assert elig['exploration_eligible'] is False
    assert any('property/air/table:within_margin' in r for r in elig['unapproved_rejects'])

    # 8. Same-side mixed low-Re + upper-margin high-Re (H3 & H1-rest) must compute/check shares AND reject exploration.
    mixed_same_side_cases = [
        # (re_a0, re_a_rest, re_b0, re_b_rest, expect_strict, exp_a, exp_b)
        (350.0, 16500.0, 85.0, 110.0, False, 0.00183049, 0.09796556),
        (380.0, 800.0, 70.0, 52000.0, False, 0.02091697, 0.00181839),
        (380.0, 16500.0, 110.0, 110.0, True, 0.001953088, 0.0),
        (500.0, 800.0, 85.0, 52000.0, True, 0.0, None),
    ]
    for re_a0, re_a_rest, re_b0, re_b_rest, expect_strict, exp_a, exp_b in mixed_same_side_cases:
        cid, field, perf = _build_field(re_a0, re_b0, re_a_rest=re_a_rest, re_b_rest=re_b_rest)
        err, acc, elig, summary = _run_pipeline(cid, field, perf)
        assert err is not None and 'optimization qualification failed' in str(err)
        assert acc is not None and acc['passed'] is False and acc['strict_passed'] is expect_strict
        assert any('outside the permitted range' in r for r in acc['low_re_corners']['reasons'])
        assert elig['design_eligible'] is expect_strict
        assert elig['formal_eligible'] is False
        assert elig['exploration_eligible'] is False
        assert summary == (False, False)
        assert elig['low_re_heat_share']['A'] is not None
        assert elig['low_re_heat_share']['B'] is not None
        assert elig['low_re_heat_share']['A'] == pytest.approx(exp_a, abs=1e-4)
        if exp_b is not None:
            assert elig['low_re_heat_share']['B'] == pytest.approx(exp_b, abs=1e-4)
        else:
            assert 0.0 < elig['low_re_heat_share']['B'] < 0.05

    # Swapped fluid sides on same-side mixed low+high (water on A, air on B).
    for re_a0, re_a_rest, re_b0, re_b_rest, expect_strict in (
        (85.0, 52000.0, 500.0, 800.0, True),
        (70.0, 52000.0, 380.0, 800.0, False),
    ):
        cid, field, perf = _build_field(
            re_a0, re_b0, fluid_a='water', fluid_b='air', re_a_rest=re_a_rest, re_b_rest=re_b_rest,
        )
        err, acc, elig, summary = _run_pipeline(cid, field, perf)
        assert err is not None and acc is not None and acc['passed'] is False and acc['strict_passed'] is expect_strict
        assert elig['formal_eligible'] is False and elig['exploration_eligible'] is False
        assert summary == (False, False)
        assert elig['low_re_heat_share']['A'] is not None and elig['low_re_heat_share']['A'] > 0.0
        assert elig['low_re_heat_share']['B'] is not None

    # Same-side both-margin (380-16500) still runs field/h_v/explicit-0.0-limit checks.
    cid, field, perf = _build_field(380.0, 110.0, re_a_rest=16500.0)
    err, acc, elig, _ = _run_pipeline(cid, field, perf, corner_limit=0.0, cap=0.0)
    assert err is not None and acc is not None and acc['passed'] is False
    assert any('exceeds the limit' in r for r in acc['low_re_corners']['reasons'])
    assert elig['low_re_heat_share']['A'] == pytest.approx(0.001953088, abs=1e-6)
    assert elig['exploration_eligible'] is False

    for kw, expected_substr in (
        ({'corrupt_hv_side': 'A'}, 'saved h_v differs'),
        ({'drop_field': 'ucA'}, 'field evidence'),
    ):
        cid, field, perf = _build_field(380.0, 110.0, re_a_rest=16500.0, **kw)
        err, acc, elig, _ = _run_pipeline(cid, field, perf)
        assert err is not None and acc is not None and acc['passed'] is False
        assert any(expected_substr in r for r in acc['low_re_corners']['reasons'])
        assert elig['exploration_eligible'] is False

    # Defense-in-depth: tampered passed=True on mixed 350-16500 outside_limit stays rejected by verification_policy.
    cid, field, perf = _build_field(350.0, 85.0, re_a_rest=16500.0, re_b_rest=110.0)
    _, acc_mixed, _, _ = _run_pipeline(cid, field, perf)
    assert acc_mixed is not None and acc_mixed['passed'] is False
    tampered_acc = {
        **acc_mixed,
        'passed': True,
        'low_re_corners': {**acc_mixed['low_re_corners'], 'passed': True, 'reasons': []},
    }
    ev_tampered = mc._field_evidence_before_release(
        field, perf.qualification, tampered_acc,
        low_re_eligibility_cap=1.0, include_low_re_margin=True,
    )
    assert ev_tampered['eligibility']['formal_eligible'] is False
    assert ev_tampered['eligibility']['exploration_eligible'] is False

    # 9. Native one-ULP lower-margin boundary (nextafter(ab_lo, -inf)) for both air (360) and water (81).
    for fluid_side, ab_lo, exp_share, high_re in (
        ('A', 360.0, 0.02006011099244593, 16500.0),
        ('B', 81.0, 0.09525851729009278, 52000.0),
    ):
        last_margin = math.nextafter(ab_lo, -math.inf)
        first_outside = math.nextafter(last_margin, -math.inf)
        for re_val, expect_strict in ((ab_lo, True), (last_margin, True), (first_outside, False)):
            re_a0, re_b0 = (re_val, 110.0) if fluid_side == 'A' else (500.0, re_val)
            cid, field, perf = _build_field(re_a0, re_b0)
            err, acc, elig, summary = _run_pipeline(cid, field, perf)
            assert err is None, f'boundary ({fluid_side}={re_val!r}) failed: {err}'
            assert acc is not None and acc['passed'] is True and acc['strict_passed'] is expect_strict
            assert elig['formal_eligible'] is False
            assert elig['exploration_eligible'] is True
            assert summary == (False, True)
            assert elig['low_re_heat_share'][fluid_side] == pytest.approx(exp_share, abs=1e-4)
            other = 'B' if fluid_side == 'A' else 'A'
            assert elig['low_re_heat_share'][other] == 0.0

        # Explicit cap=0.0, missing speed, corrupted h_v, and same-side high-Re margin all fail at last_margin.
        re_a0, re_b0 = (last_margin, 110.0) if fluid_side == 'A' else (500.0, last_margin)
        cid, field, perf = _build_field(re_a0, re_b0)
        err, acc, elig, summary = _run_pipeline(cid, field, perf, corner_limit=0.0, cap=0.0)
        assert err is not None and acc is not None and acc['passed'] is False and acc['strict_passed'] is True
        assert any('exceeds the limit' in r for r in acc['low_re_corners']['reasons'])
        assert elig['low_re_heat_share'][fluid_side] == pytest.approx(exp_share, abs=1e-4)
        assert elig['exploration_eligible'] is False and summary == (False, False)

        for kw, reason_sub in (
            ({'drop_field': 'uc' + fluid_side}, 'field evidence'),
            ({'corrupt_hv_side': fluid_side}, 'saved h_v differs'),
        ):
            cid, field, perf = _build_field(re_a0, re_b0, **kw)
            err, acc, elig, summary = _run_pipeline(cid, field, perf)
            assert err is not None and acc is not None and acc['passed'] is False and acc['strict_passed'] is True
            assert any(reason_sub in r for r in acc['low_re_corners']['reasons'])
            assert elig['exploration_eligible'] is False and summary == (False, False)

        hi_kw = {'re_a_rest': high_re} if fluid_side == 'A' else {'re_b_rest': high_re}
        cid, field, perf = _build_field(re_a0, re_b0, **hi_kw)
        err, acc, elig, summary = _run_pipeline(cid, field, perf)
        assert err is not None and acc is not None and acc['passed'] is False and acc['strict_passed'] is True
        assert any('outside the permitted range' in r for r in acc['low_re_corners']['reasons'])
        assert elig['low_re_heat_share'][fluid_side] is not None and elig['low_re_heat_share'][fluid_side] > 0.0
        assert elig['formal_eligible'] is False and elig['exploration_eligible'] is False and summary == (False, False)

    # 10. Non-parametric path (include_low_re_margin=False) leaves lower-margin behavior unchanged.
    cid, field, perf = _build_field(500.0, 85.0)
    err, acc, elig, _ = _run_pipeline(cid, field, perf, corner_limit=0.05, cap=0.05, include_margin=False)
    assert err is None
    assert acc is not None and 'low_re_corners' not in acc
    assert elig['low_re_heat_share'] == {'A': None, 'B': None}
    assert elig['formal_eligible'] is False and elig['exploration_eligible'] is False
