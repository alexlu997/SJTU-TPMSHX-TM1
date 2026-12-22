import pytest

from tm1.physical_models.envelope import (
    ChokedFlowError, predict_outlet_p_sq,
    mach, assess_solution_validity, gate_solution,
)

def test_predict_outlet_p_sq_matches_closed_form():
    P_in, T, C, L, R = 192362.0, 800.0, 5.0e4, 0.182, 287.05
    expected = P_in ** 2 - 2.0 * R * T * C * L
    assert predict_outlet_p_sq(P_in, T, C, L, R=R) == pytest.approx(expected)

def test_predict_outlet_p_sq_goes_negative_when_overdriven():
    assert predict_outlet_p_sq(192362.0, 800.0, C_est=1.0e6, L=0.7) < 0.0

def test_choked_error_is_runtimeerror_subclass():
    assert issubclass(ChokedFlowError, RuntimeError)

def test_mach_air_800K():
    assert mach(20.0, 800.0) == pytest.approx(0.0353, abs=2e-3)

def test_assess_validity_clean_case_passes():
    valid, reasons = assess_solution_validity(P_abs_min=173.4e3, vmax=8.5,
                                              T_ref=800.0)
    assert valid is True and reasons == []

def test_assess_validity_flags_negative_pressure():
    valid, reasons = assess_solution_validity(P_abs_min=-12.8e3, vmax=8.0,
                                              T_ref=800.0)
    assert valid is False
    assert any('pressure' in r.lower() for r in reasons)

def test_assess_validity_flags_supersonic():
    valid, reasons = assess_solution_validity(P_abs_min=150e3, vmax=1964.0,
                                              T_ref=800.0)
    assert valid is False
    assert any('supersonic' in r.lower() or 'ma' in r.lower() for r in reasons)

def test_gate_solution_clean_returns_valid_no_raise():
    valid, reasons = gate_solution(173.4e3, 8.5, 800.0, mode='raise', dims='2D')
    assert valid is True and reasons == []

def test_gate_solution_raises_on_blowup_in_raise_mode():
    with pytest.raises(ChokedFlowError):
        gate_solution(150e3, 1964.0, 800.0, mode='raise', dims='3D')

def test_gate_solution_warn_mode_returns_invalid_no_raise():
    valid, reasons = gate_solution(150e3, 1964.0, 800.0, mode='warn', dims='2D')
    assert valid is False and reasons

def test_gate_solution_message_carries_dims_label():
    try:
        gate_solution(150e3, 1964.0, 800.0, mode='raise', dims='2D')
    except ChokedFlowError as e:
        assert '2D' in str(e)
    else:
        pytest.fail("expected ChokedFlowError")
