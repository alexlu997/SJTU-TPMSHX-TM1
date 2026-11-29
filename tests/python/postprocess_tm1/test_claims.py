"""Truth-table tests for independent claim field mapping."""
from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from tm1.data_types.field_result import FieldResult
from tm1.data_types.portable_data import mutable_data
from tm1.postprocess.api import evaluate, evaluate_applicability, evaluate_qualification
from tm1.postprocess.claims import DESIGN_GATES, claim_fields
from tests.python.postprocess_tm1.test_applicability import sample
from tests.python.postprocess_tm1.test_qualification import qualified_result, required_metrics


def _range_sample(lo, hi, bounds=(100.0, 200.0), *, size=2, **overrides):
    row = sample(lo, hi, bounds=bounds, size=size)
    row.update(overrides)
    return row


def _qualified_2d_true_h():
    field = qualified_result(2)
    metadata = mutable_data(field.metadata)
    metadata["thermal_mode"] = "true_h"
    metadata["diagnostics"]["true_h_balance"] = {
        "converged": True,
        "enthalpy_clip_counts": {"total": [0, 0]},
        "effective_settings": {"coupled_energy_tol": 0.001, "equation_energy_tol": 0.001},
        "coupled_energy_balance": {"ratio": 0.0002},
        "equation_energy_balance": {"ratio": 0.0003},
    }
    return replace(field, metadata=metadata)


def _quick_range_record(
    code: str,
    *,
    stage: str,
    side: str,
    source: tuple[str, ...],
    quantity: str,
    unit: str,
    bounds: tuple[float, float],
    value: float | None,
    low: int = 0,
    high: int = 0,
    nonfinite: int = 0,
    condition_id: int = 1,
) -> dict:
    suffix = {
        "property.temperature_range": "_K",
        "nu.re_range": "",
    }[code]
    details = {
        "severity": "warning",
        "route": "quick_design",
        "stage": stage,
        "side": side,
        "layout": "scalar",
        "source": list(source),
        "shape": [],
        "quantity": quantity,
        "unit": unit,
        "low": low,
        "high": high,
        "size": 1,
        "nonfinite": nonfinite,
        "minimum" + suffix: value,
        "maximum" + suffix: value,
        "minimum_index": None if value is None else [],
        "maximum_index": None if value is None else [],
        "bounds" + suffix: list(bounds),
        "finite_status": "available" if value is not None else "no_finite_samples",
        "last": None,
        "last_status": "not_recorded",
        "condition_id": condition_id,
    }
    return {"code": code, "message": "", "details": details}


def _assert_json_safe_and_no_claim_level(claims: dict) -> None:
    assert "claim_level" not in claims
    assert claims["experimental_validation"] == "not_established"
    json.dumps(claims, allow_nan=False)


def test_eligible_2d_run_claims():
    field = _qualified_2d_true_h()
    qualification = evaluate_qualification(field, required_metrics(2))
    claims = claim_fields(
        "run",
        qualification,
        applicability_evidence=field.metadata["applicability_evidence"],
    )

    _assert_json_safe_and_no_claim_level(claims)
    assert "study" not in claims
    assert claims["design"]["status"] == "eligible"
    assert claims["design"]["reasons"] == []
    assert claims["design"]["gates"] == {gate: True for gate in DESIGN_GATES}
    assert claims["optimization"] == {"status": "passed", "reasons": [], "deferred": []}
    assert claims["extrapolated"] is False
    assert claims["screening"] is False
    assert len(claims["ranges"]) == 2
    assert [row["group"] for row in claims["ranges"]] == ["inlet", "final"]
    for row in claims["ranges"]:
        assert row["status"] == "within_original"
        assert row["observed_min"] == pytest.approx(100.0)
        assert row["observed_max"] == pytest.approx(200.0)
        assert row["allowed_min"] == pytest.approx(90.0)
        assert row["allowed_max"] == pytest.approx(220.0)
        assert row["unit"] == "-"
        assert row["bounds_status"] == "recorded"
        assert row["extrapolated"] is False
        assert row["study_exception"] is False


def test_rejected_applicability_outside_limit():
    field = _qualified_2d_true_h()
    metadata = mutable_data(field.metadata)
    metadata["applicability_evidence"]["final"][0]["minimum"] = (85.0, (0,))
    metadata["applicability_evidence"]["final"][0]["low"] = 1
    field = replace(field, metadata=metadata)
    qualification = evaluate_qualification(field, required_metrics(2))

    claims = claim_fields(
        "run",
        qualification,
        applicability_evidence=field.metadata["applicability_evidence"],
    )

    _assert_json_safe_and_no_claim_level(claims)
    assert claims["design"]["status"] == "rejected"
    assert claims["design"]["reasons"] == ["applicability"]
    assert claims["design"]["gates"]["applicability"] is False
    assert claims["design"]["gates"]["convergence"] is True
    assert claims["optimization"] == {
        "status": "failed",
        "reasons": ["applicability"],
        "deferred": [],
    }
    assert claims["extrapolated"] is False
    inlet, final = claims["ranges"]
    assert inlet["status"] == "within_original"
    assert final["status"] == "outside_limit"
    assert final["observed_min"] == pytest.approx(85.0)
    assert final["observed_max"] == pytest.approx(200.0)
    assert final["allowed_min"] == pytest.approx(90.0)
    assert final["allowed_max"] == pytest.approx(220.0)
    assert final["extrapolated"] is False
    assert final["study_exception"] is False

    # Native evaluate_qualification catch branches omit "checks" while evidence stays on metadata.
    for mutate in (
        lambda meta: meta["applicability_evidence"]["final"][0].__setitem__("size", 0),
        lambda meta: meta["applicability_evidence"].__setitem__("version", "future"),
        lambda meta: meta.__setitem__("applicability_evidence", []),
    ):
        bad_field = _qualified_2d_true_h()
        bad_meta = mutable_data(bad_field.metadata)
        mutate(bad_meta)
        bad_field = replace(bad_field, metadata=bad_meta)
        catch_qualification = evaluate_qualification(bad_field, required_metrics(2))
        assert "checks" not in catch_qualification["applicability"]
        assert catch_qualification["applicability"]["passed"] is False
        assert catch_qualification["applicability"]["reason"]

        catch_claims = claim_fields(
            "run",
            catch_qualification,
            applicability_evidence=bad_field.metadata["applicability_evidence"],
        )
        _assert_json_safe_and_no_claim_level(catch_claims)
        assert catch_claims["design"]["status"] == "rejected"
        assert catch_claims["design"]["reasons"] == ["applicability"]
        assert catch_claims["design"]["gates"]["applicability"] is False
        assert catch_claims["optimization"] == {
            "status": "failed",
            "reasons": ["applicability"],
            "deferred": [],
        }
        assert catch_claims["ranges"] == []
        assert catch_claims["extrapolated"] is False

    # Full-solve geometry evidence keeps hard_bounds unrelaxed (5-10 mm rejects 10.5 mm).
    geo_field = _qualified_2d_true_h()
    geo_meta = mutable_data(geo_field.metadata)
    geo_sample = _range_sample(
        10.5,
        10.5,
        bounds=(5.0, 10.0),
        size=1,
        shape=(1,),
        high=1,
        side="AB",
        source=("geometry", "Gyroid"),
        quantity="cell length",
        unit="mm",
        constraint="hard_bounds",
    )
    geo_meta["applicability_evidence"]["inlet"].append(geo_sample)
    geo_field = replace(geo_field, metadata=geo_meta)
    geo_qualification = evaluate_qualification(geo_field, required_metrics(2))
    geo_claims = claim_fields(
        "run",
        geo_qualification,
        applicability_evidence=geo_field.metadata["applicability_evidence"],
    )
    _assert_json_safe_and_no_claim_level(geo_claims)
    geo_row = [r for r in geo_claims["ranges"] if r["source"] == ["geometry", "Gyroid"]][0]
    assert geo_row["status"] == "outside_limit"
    assert geo_row["allowed_min"] == pytest.approx(5.0)
    assert geo_row["allowed_max"] == pytest.approx(10.0)
    assert geo_row["extrapolated"] is False
    assert geo_claims["design"]["status"] == "rejected"


def test_unverified_not_a_full_solve():
    quick_field = FieldResult(
        result_id="quick-1",
        case_id="case-1",
        backend_id="cpp",
        backend_version="quick_design_v1",
        fields={
            "Ta": np.full((2, 2, 1), 400.0),
            "Tb": np.full((2, 2, 1), 350.0),
            "Ts": np.full((2, 2, 1), 375.0),
        },
        boundary_fluxes={
            side: {"mass_flow_kg_s": 0.1, "cp_J_kgK": 1000.0, "inlet_temperature_K": tin}
            for side, tin in (("A", 500.0), ("B", 300.0))
        },
        pressure_evidence={
            side: {"inlet_absolute_Pa": 200000.0, "outlet_absolute_Pa": 199000.0}
            for side in ("A", "B")
        },
        run_status={"execution": "completed", "converged": True, "screening": True},
        metadata={
            "mode": "quick_design",
            "dimension": 3,
            "model": "plug_ltne_analytic_dp_v1",
            "parameters": {"arrangement": "cross"},
        },
    )
    performance = evaluate(quick_field)
    claims = claim_fields("run", performance.qualification)

    _assert_json_safe_and_no_claim_level(claims)
    assert claims["design"]["status"] == "unverified"
    assert claims["design"]["gates"]["execution"] is True
    assert claims["design"]["gates"]["convergence"] is True
    assert claims["design"]["gates"]["full_solve"] is None
    assert claims["design"]["gates"]["physical"] is None
    assert "full_solve" in claims["design"]["reasons"]
    assert claims["optimization"]["status"] == "unverified"
    assert claims["ranges"] == []
    assert claims["extrapolated"] is False
    assert claims["screening"] is False


def test_sco2_with_model_scope_deferred():
    field = qualified_result(3)
    metadata = mutable_data(field.metadata)
    metadata["execution_record"]["sides"]["A"]["fluid"] = "sco2"
    field = replace(field, metadata=metadata)
    qualification = evaluate_qualification(field, required_metrics(3))

    claims = claim_fields(
        "run",
        qualification,
        applicability_evidence=field.metadata["applicability_evidence"],
    )

    _assert_json_safe_and_no_claim_level(claims)
    assert claims["design"]["status"] == "unverified"
    assert claims["design"]["reasons"] == ["model_scope"]
    assert claims["design"]["gates"]["model_scope"] is None
    assert claims["design"]["gates"]["applicability"] is True
    assert claims["optimization"] == {
        "status": "passed",
        "reasons": [],
        "deferred": ["model_scope"],
    }
    assert claims["extrapolated"] is False


def test_within_margin_marks_extrapolation_while_keeping_eligibility():
    field = _qualified_2d_true_h()
    metadata = mutable_data(field.metadata)
    metadata["applicability_evidence"]["final"][0]["minimum"] = (95.0, (0,))
    metadata["applicability_evidence"]["final"][0]["low"] = 1
    field = replace(field, metadata=metadata)
    qualification = evaluate_qualification(field, required_metrics(2))

    claims = claim_fields(
        "run",
        qualification,
        applicability_evidence=field.metadata["applicability_evidence"],
    )

    _assert_json_safe_and_no_claim_level(claims)
    assert claims["design"]["status"] == "eligible"
    assert claims["optimization"]["status"] == "passed"
    assert claims["extrapolated"] is True
    inlet, final = claims["ranges"]
    assert inlet["status"] == "within_original" and inlet["extrapolated"] is False
    assert final["status"] == "within_margin" and final["extrapolated"] is True
    assert final["study_exception"] is False
    assert final["observed_min"] == pytest.approx(95.0)
    assert final["allowed_min"] == pytest.approx(90.0)
    assert final["allowed_max"] == pytest.approx(220.0)


def test_nonfinite_raw_temperature_invalid_with_saved_converged_flag():
    field = _qualified_2d_true_h()
    fields = mutable_data(field.fields)
    fields["Ta"] = np.full((2, 2), 350.0)
    fields["Ta"][0, 1] = float("nan")
    metadata = mutable_data(field.metadata)
    bad_temp = _range_sample(
        300.0,
        400.0,
        bounds=(250.0, 500.0),
        source=("property", "air_cp"),
        quantity="T",
        unit="K",
        nonfinite=1,
        maximum=None,
    )
    metadata["applicability_evidence"]["final"].append(bad_temp)
    field = replace(field, fields=fields, metadata=metadata)
    assert field.run_status["converged"] is True
    qualification = evaluate_qualification(field, required_metrics(2))

    claims = claim_fields(
        "run",
        qualification,
        applicability_evidence=field.metadata["applicability_evidence"],
    )

    _assert_json_safe_and_no_claim_level(claims)
    assert claims["design"]["status"] == "rejected"
    assert claims["design"]["gates"]["convergence"] is False
    assert claims["design"]["gates"]["applicability"] is False
    assert "convergence" in claims["design"]["reasons"]
    assert "applicability" in claims["design"]["reasons"]
    assert claims["optimization"]["status"] == "failed"
    assert claims["extrapolated"] is False
    temp_rows = [row for row in claims["ranges"] if row["quantity"] == "T"]
    assert len(temp_rows) == 1
    assert temp_rows[0]["group"] == "final"
    assert temp_rows[0]["status"] == "invalid"
    assert temp_rows[0]["observed_min"] == pytest.approx(300.0)
    assert temp_rows[0]["observed_max"] is None
    assert temp_rows[0]["allowed_min"] == pytest.approx(225.0)
    assert temp_rows[0]["allowed_max"] == pytest.approx(550.0)
    assert temp_rows[0]["unit"] == "K"
    assert temp_rows[0]["bounds_status"] == "recorded"
    assert temp_rows[0]["extrapolated"] is False


def test_same_side_and_quantity_keep_distinct_inlet_and_final_groups():
    field = _qualified_2d_true_h()
    metadata = mutable_data(field.metadata)
    source = ("nu", "air", "Gyroid")
    inlet_row = _range_sample(
        420.0, 420.0, bounds=(400.0, 16000.0), source=source, side="A", quantity="Re", unit="-"
    )
    final_row = _range_sample(
        380.0, 2000.0, bounds=(400.0, 16000.0), source=source, side="A", quantity="Re", unit="-"
    )
    metadata["applicability_evidence"] = {
        "version": "applicability_evidence_v1",
        "inlet_recorded": True,
        "inlet": [inlet_row],
        "final": [final_row],
        "required": [{"group": "final", "side": "A", "source": source}],
        "scope_notes": [],
    }
    field = replace(field, metadata=metadata)
    qualification = evaluate_qualification(field, required_metrics(2))

    claims = claim_fields(
        "run",
        qualification,
        applicability_evidence=field.metadata["applicability_evidence"],
    )

    _assert_json_safe_and_no_claim_level(claims)
    assert len(claims["ranges"]) == 2
    inlet, final = claims["ranges"]
    assert inlet["group"] == "inlet" and final["group"] == "final"
    assert inlet["side"] == final["side"] == "A"
    assert inlet["quantity"] == final["quantity"] == "Re"
    assert inlet["source"] == final["source"] == ["nu", "air", "Gyroid"]
    assert inlet["status"] == "within_original"
    assert inlet["observed_min"] == pytest.approx(420.0)
    assert inlet["extrapolated"] is False
    assert final["status"] == "within_margin"
    assert final["observed_min"] == pytest.approx(380.0)
    assert final["observed_max"] == pytest.approx(2000.0)
    assert final["extrapolated"] is True
    assert claims["extrapolated"] is True


def test_bo_condition_strict_failure_with_study_permission_on_one_group_only():
    field = _qualified_2d_true_h()
    metadata = mutable_data(field.metadata)
    source = ("nu", "air", "Gyroid")
    inlet_row = _range_sample(
        200.0, 200.0, bounds=(400.0, 16000.0), source=source, side="A", quantity="Re", unit="-"
    )
    final_row = _range_sample(
        300.0, 2000.0, bounds=(400.0, 16000.0), source=source, side="A", quantity="Re", unit="-"
    )
    metadata["applicability_evidence"] = {
        "version": "applicability_evidence_v1",
        "inlet_recorded": True,
        "inlet": [inlet_row],
        "final": [final_row],
        "required": [{"group": "final", "side": "A", "source": source}],
        "scope_notes": [],
    }
    field = replace(field, metadata=metadata)
    qualification = evaluate_qualification(field, required_metrics(2))
    applicability = evaluate_applicability(field)
    final_check = {"group": "final", **mutable_data(applicability["checks"]["final"][0])}
    study_acceptance = {
        "passed": True,
        "strict_passed": False,
        "nu_re_extrapolated": True,
        "extrapolation_checks": [final_check],
    }

    claims = claim_fields(
        "bo_condition",
        qualification,
        applicability_evidence=field.metadata["applicability_evidence"],
        study_acceptance=study_acceptance,
    )

    _assert_json_safe_and_no_claim_level(claims)
    assert claims["design"]["status"] == "rejected"
    assert claims["design"]["gates"]["applicability"] is False
    assert claims["design"]["reasons"] == ["applicability"]
    assert claims["optimization"]["status"] == "failed"
    assert claims["optimization"]["reasons"] == ["applicability"]
    assert claims["study"]["accepted"] is True
    assert claims["study"]["strict_passed"] is False
    assert claims["study"]["exception"] == "nu_re_extrapolation"
    assert len(claims["study"]["checks"]) == 1
    assert claims["study"]["checks"][0]["group"] == "final"
    assert claims["study"]["checks"][0]["observed_min"] == pytest.approx(300.0)
    assert claims["study"]["checks"][0]["allowed_min"] == pytest.approx(360.0)
    assert claims["study"]["checks"][0]["allowed_max"] == pytest.approx(17600.0)

    inlet, final = claims["ranges"]
    assert inlet["group"] == "inlet"
    assert inlet["status"] == "outside_limit"
    assert inlet["study_exception"] is False
    assert inlet["extrapolated"] is False
    assert final["group"] == "final"
    assert final["status"] == "outside_limit"
    assert final["study_exception"] is True
    assert final["extrapolated"] is True
    assert claims["extrapolated"] is True
    assert claims["screening"] is False


def test_bo_condition_without_applicability_evidence_marks_bounds_not_recorded():
    field = _qualified_2d_true_h()
    qualification = evaluate_qualification(field, required_metrics(2))
    study_acceptance = {
        "passed": True,
        "strict_passed": True,
        "nu_re_extrapolated": False,
        "extrapolation_checks": [],
    }

    claims = claim_fields(
        "bo_condition",
        qualification,
        applicability_evidence=None,
        study_acceptance=study_acceptance,
    )

    _assert_json_safe_and_no_claim_level(claims)
    assert claims["design"]["status"] == "eligible"
    assert claims["study"] == {
        "accepted": True,
        "strict_passed": True,
        "exception": "none",
        "checks": [],
    }
    assert len(claims["ranges"]) == 2
    for row in claims["ranges"]:
        assert row["status"] == "within_original"
        assert row["bounds_status"] == "not_recorded"
        assert row["observed_min"] is None
        assert row["observed_max"] is None
        assert row["allowed_min"] is None
        assert row["allowed_max"] is None
        assert row["unit"] is None


@pytest.mark.parametrize(
    ("row", "expected_gates"),
    [
        (
            {
                "feasible": False,
                "reason": "",  # Contradictory display text must be ignored.
                "code": "quick.water_invalid_final",
                "details": (
                    {
                        "code": "quick.water_invalid_final",
                        "message": "water-state-invalid@final",
                        "details": {"condition_id": 1},
                    },
                ),
                "percase": [
                    {
                        "case": 1,
                        "run_status": {"execution": "failed", "converged": False},
                        "acceptance_records": (
                            {
                                "code": "quick.water_invalid_final",
                                "message": "water-state-invalid@final",
                                "details": {"condition_id": 1},
                            },
                        ),
                        "warning_records": (),
                    }
                ],
            },
            {"execution": False, "convergence": False, "metrics": None, "applicability": None},
        ),
        (
            {
                "feasible": False,
                "reason": "dP>lim@s_max",
                "code": "quick.pressure_at_max_span",
                "details": (
                    {
                        "code": "quick.pressure_at_max_span",
                        "message": "dP>lim@s_max",
                        "details": {"arrangement": "cross"},
                    },
                ),
                "percase": [],
            },
            {"execution": None, "convergence": None, "metrics": None, "applicability": None},
        ),
        (
            {
                "feasible": False,
                "reason": "",
                "code": "quick.water_search_exhausted",
                "details": (
                    {
                        "code": "quick.water_search_exhausted",
                        "message": "water-state-search-exhausted",
                        "details": {"condition_id": 1},
                    },
                ),
                "percase": [],
            },
            {"execution": False, "convergence": None, "metrics": None, "applicability": None},
        ),
        (
            {
                "feasible": False,
                "reason": "",
                "code": "quick.not_converged_final",
                "details": (
                    {
                        "code": "quick.not_converged_final",
                        "message": "not-converged@final",
                        "details": {"condition_id": 1},
                    },
                    {
                        "code": "quick.nonfinite_final",
                        "message": "nonfinite@final",
                        "details": {"condition_id": 1, "metric_names": ["Q_cold_W"]},
                    },
                ),
                "percase": [
                    {
                        "case": 1,
                        "run_status": {},
                        "acceptance_records": (
                            {
                                "code": "quick.not_converged_final",
                                "message": "not-converged@final",
                                "details": {"condition_id": 1},
                            },
                            {
                                "code": "quick.nonfinite_final",
                                "message": "nonfinite@final",
                                "details": {"condition_id": 1, "metric_names": ["Q_cold_W"]},
                            },
                        ),
                        "warning_records": (
                            {
                                "code": "quick.thermal_budget",
                                "message": "Quick-design thermal solve did not converge.",
                                "details": {"severity": "warning", "condition_id": 1},
                            },
                        ),
                    }
                ],
            },
            {"execution": None, "convergence": False, "metrics": False, "applicability": None},
        ),
    ],
    ids=[
        "water-invalid-final",
        "pressure-at-max-span",
        "water-search-exhausted",
        "not-converged-and-nonfinite-final",
    ],
)
def test_quick_design_failed_row_reads_5e_records_without_full_run_status(row, expected_gates):
    claims = claim_fields("quick_design_row", screening=row)

    _assert_json_safe_and_no_claim_level(claims)
    assert "study" not in claims
    assert claims["screening"] is True
    assert claims["design"]["status"] == "unverified"
    assert "execution" in claims["design"]["reasons"]
    for gate, value in expected_gates.items():
        assert claims["design"]["gates"][gate] is value
    assert claims["design"]["gates"]["full_solve"] is None
    assert claims["optimization"]["status"] == "unverified"
    assert "execution" in claims["optimization"]["reasons"]
    assert claims["ranges"] == []
    assert claims["extrapolated"] is False


def test_quick_design_feasible_row_reads_5e_warning_records_and_never_eligible():
    clean_row = {
        "feasible": True,
        "reason": "water-state-invalid@final",  # Ignored display text.
        "validity": "热Re↑外推",  # Ignored display text.
        "code": None,
        "details": (),
        "percase": [
            {
                "case": 1,
                "run_status": {
                    "execution": "completed",
                    "converged": True,
                    "screening": True,
                    "physical_validation": "not_established",
                    "passes": [{"converged": True, "iterations": 12, "residual": 1e-12}],
                },
                "acceptance_records": (),
                "warning_records": (
                    {
                        "code": "nu.representative_pr",
                        "message": "representative Pr notice",
                        "details": {"severity": "warning", "condition_id": 1},
                    },
                ),
            }
        ],
    }

    clean = claim_fields("quick_design_row", screening=clean_row)
    _assert_json_safe_and_no_claim_level(clean)
    assert "study" not in clean
    assert clean["screening"] is True
    assert clean["design"]["status"] == "unverified"
    assert clean["design"]["gates"] == {
        "execution": True,
        "convergence": True,
        "physical": None,
        "applicability": None,
        "metrics": None,
        "model_scope": None,
        "full_solve": None,
    }
    assert clean["design"]["reasons"] == [
        "physical",
        "applicability",
        "metrics",
        "model_scope",
        "full_solve",
    ]
    assert clean["optimization"]["status"] == "unverified"
    assert clean["ranges"] == []
    assert clean["extrapolated"] is False

    margin_warning = _quick_range_record(
        "nu.re_range",
        stage="design-inlet-pass",
        side="A",
        source=("nu", "air", "Diamond"),
        quantity="Re",
        unit="1",
        bounds=(400.0, 16000.0),
        value=17000.0,
        high=1,
    )
    outside_warning = _quick_range_record(
        "property.temperature_range",
        stage="design-dp-inlet",
        side="B",
        source=("property", "water_cp"),
        quantity="T",
        unit="K",
        bounds=(273.15, 363.15),
        value=500.0,
        high=1,
    )
    mean_outside = _quick_range_record(
        "nu.re_range",
        stage="design-mean-pass",
        side="A",
        source=("nu", "air", "Diamond"),
        quantity="Re",
        unit="1",
        bounds=(400.0, 16000.0),
        value=22000.0,
        high=1,
    )

    margin_row = {
        **clean_row,
        "percase": [{**clean_row["percase"][0], "warning_records": (margin_warning,)}],
    }
    margin = claim_fields("quick_design_row", screening=margin_row)
    _assert_json_safe_and_no_claim_level(margin)
    assert margin["extrapolated"] is True
    assert margin["design"]["gates"]["applicability"] is None
    assert len(margin["ranges"]) == 1
    assert margin["ranges"][0]["group"] == "inlet"
    assert margin["ranges"][0]["status"] == "within_margin"
    assert margin["ranges"][0]["observed_min"] == pytest.approx(17000.0)
    assert margin["ranges"][0]["allowed_min"] == pytest.approx(360.0)
    assert margin["ranges"][0]["allowed_max"] == pytest.approx(17600.0)
    assert margin["ranges"][0]["extrapolated"] is True

    outside_row = {
        **clean_row,
        "percase": [
            {
                **clean_row["percase"][0],
                "warning_records": (outside_warning, margin_warning, mean_outside),
            }
        ],
    }
    outside = claim_fields("quick_design_row", screening=outside_row)
    _assert_json_safe_and_no_claim_level(outside)
    assert outside["design"]["status"] == "unverified"
    assert outside["design"]["gates"]["applicability"] is False
    assert outside["extrapolated"] is True
    assert [(r["group"], r["quantity"], r["status"]) for r in outside["ranges"]] == [
        ("inlet", "T", "outside_limit"),
        ("inlet", "Re", "within_margin"),
        ("final", "Re", "outside_limit"),
    ]


def test_duplicate_group_keys_pair_positionally_and_mismatches_fail():
    source = ("nu", "co2", "Diamond")
    preflight = _range_sample(
        1200.0,
        1200.0,
        bounds=(1000.0, 5000.0),
        source=source,
        side="A",
        quantity="Re",
        stage="inlet-preflight",
    )
    bulk = _range_sample(
        1250.0,
        1250.0,
        bounds=(1000.0, 5000.0),
        source=source,
        side="A",
        quantity="Re",
        stage="inlet",
    )
    qualification = {
        "definition": "result_qualification_v1",
        "design": {
            "status": "eligible",
            "eligible": True,
            "requirements": {gate: True for gate in DESIGN_GATES},
            "reasons": [],
        },
        "optimization": {"status": "passed", "passed": True, "reasons": [], "deferred": []},
        "applicability": {
            "passed": True,
            "checks": [
                {
                    "group": "inlet",
                    "side": "A",
                    "source": list(source),
                    "quantity": "Re",
                    "status": "within_original",
                    "passed": True,
                },
                {
                    "group": "inlet",
                    "side": "A",
                    "source": list(source),
                    "quantity": "Re",
                    "status": "within_original",
                    "passed": True,
                },
            ],
        },
    }
    evidence = {
        "version": "applicability_evidence_v1",
        "inlet_recorded": True,
        "inlet": [preflight, bulk],
        "final": [],
        "required": [],
        "scope_notes": [],
    }

    claims = claim_fields("run", qualification, applicability_evidence=evidence)
    _assert_json_safe_and_no_claim_level(claims)
    assert [row["observed_min"] for row in claims["ranges"]] == [
        pytest.approx(1200.0),
        pytest.approx(1250.0),
    ]

    truncated = {**evidence, "inlet": [preflight]}
    with pytest.raises(ValueError, match="applicability_evidence"):
        claim_fields("run", qualification, applicability_evidence=truncated)


def test_missing_qualification_and_unavailable_or_signed_range_samples():
    uncaptured = _range_sample(100.0, 200.0, captured=False, minimum=None, maximum=None)
    signed = _range_sample(
        -0.01, 0.3, bounds=(0.0, 1.0), source=("property", "signed_test"), quantity="x"
    )
    evidence = {
        "version": "applicability_evidence_v1",
        "inlet_recorded": True,
        "inlet": [uncaptured],
        "final": [signed],
        "required": [],
        "scope_notes": [],
    }

    claims = claim_fields("run", None, applicability_evidence=evidence)

    _assert_json_safe_and_no_claim_level(claims)
    assert claims["design"] == {
        "status": "unverified",
        "reasons": [],
        "gates": {gate: None for gate in DESIGN_GATES},
    }
    assert claims["optimization"] == {"status": "unverified", "reasons": [], "deferred": []}
    assert claims["extrapolated"] is False
    first, second = claims["ranges"]
    assert first["status"] == "unavailable" and first["bounds_status"] == "unavailable"
    assert first["observed_min"] is None and first["allowed_min"] is None
    assert second["status"] == "domain_rule_required" and second["bounds_status"] == "recorded"
    assert second["extrapolated"] is False


def test_experimental_validation_cannot_be_overridden_and_invalid_inputs_fail():
    field = _qualified_2d_true_h()
    qualification = evaluate_qualification(field, required_metrics(2))
    rogue = dict(qualification, experimental_validation="validated")
    claims = claim_fields(
        "run", rogue, applicability_evidence=field.metadata["applicability_evidence"]
    )
    assert claims["experimental_validation"] == "not_established"

    with pytest.raises(ValueError, match="unsupported claim kind"):
        claim_fields("unknown")
    with pytest.raises(ValueError, match="study_acceptance"):
        claim_fields("run", qualification, study_acceptance={"passed": True})
    with pytest.raises(ValueError, match="screening"):
        claim_fields("run", qualification, screening={"feasible": True})
    with pytest.raises(ValueError, match="quick_design_row"):
        claim_fields("quick_design_row")
    with pytest.raises(ValueError, match="quick_design_row"):
        claim_fields("quick_design_row", qualification)
    with pytest.raises(ValueError, match="quick_design_row"):
        claim_fields(
            "quick_design_row",
            applicability_evidence=field.metadata["applicability_evidence"],
        )
    missing_checks = mutable_data(qualification)
    del missing_checks["applicability"]["checks"]
    with pytest.raises(ValueError, match="missing 'checks'"):
        claim_fields("run", missing_checks)
    with pytest.raises(ValueError, match="unsupported qualification definition"):
        claim_fields("run", {"definition": "result_qualification_v9"})
    with pytest.raises(ValueError, match="unsupported qualification definition"):
        claim_fields("run", {"design": {"status": "rejected"}})
    with pytest.raises(ValueError, match="unsupported applicability evidence version"):
        claim_fields("run", None, applicability_evidence={"version": "future"})
    with pytest.raises(TypeError, match="applicability_evidence must be a mapping or None"):
        claim_fields("run", qualification, applicability_evidence=[])
    with pytest.raises(ValueError, match="Step 5E"):
        claim_fields("quick_design_row", screening={"run_status": {"execution": "completed"}})
    with pytest.raises(ValueError, match="unsupported quick design range record code"):
        claim_fields(
            "quick_design_row",
            screening={
                "code": None,
                "details": (),
                "percase": [
                    {
                        "run_status": {"execution": "completed", "converged": True},
                        "acceptance_records": (),
                        "warning_records": (
                            {"code": "geometry.fit_range", "message": "", "details": {}},
                        ),
                    }
                ],
            },
        )
