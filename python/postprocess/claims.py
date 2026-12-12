"""Map recorded qualification, range, study, and screening evidence to claim fields."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from tm1.physical_models.range_policy import assess_range

CLAIM_KINDS: tuple[str, ...] = ("run", "bo_condition", "quick_design_row")
DESIGN_GATES: tuple[str, ...] = (
    "execution",
    "convergence",
    "physical",
    "applicability",
    "metrics",
    "model_scope",
    "full_solve",
)
DESIGN_STATUSES: tuple[str, ...] = ("eligible", "rejected", "unverified")
OPTIMIZATION_STATUSES: tuple[str, ...] = ("passed", "failed", "unverified")
EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED = "not_established"
_RANGE_GROUPS: tuple[str, ...] = ("inlet", "final")
_RANGE_STATUSES: frozenset[str] = frozenset(
    {
        "within_original",
        "within_margin",
        "outside_limit",
        "invalid",
        "unavailable",
        "domain_rule_required",
    }
)
_QUICK_EXECUTION_FAILURE_CODES: frozenset[str] = frozenset(
    {
        "quick.water_invalid_final",
        "quick.water_search_exhausted",
    }
)
_QUICK_CONVERGENCE_FAILURE_CODES: frozenset[str] = frozenset(
    {
        "quick.not_converged_final",
        "quick.water_invalid_final",
        "quick.thermal_budget",
    }
)
_QUICK_METRICS_FAILURE_CODES: frozenset[str] = frozenset(
    {
        "quick.nonfinite_final",
    }
)
_QUICK_RANGE_RECORD_SUFFIXES: dict[str, str] = {
    "property.temperature_range": "_K",
    "nu.re_range": "",
}
_UNSUPPORTED_QUICK_RANGE_CODES: frozenset[str] = frozenset(
    {
        "geometry.fit_range",
        "df.extrapolation",
        "nu.pr_range",
    }
)
_QUICK_RANGE_GROUPS: dict[str, str] = {
    "design-dp-inlet": "inlet",
    "design-inlet-pass": "inlet",
    "design-mean-pass": "final",
    "design-nu-representative-pr": "final",
}


def _optional_bool(value: Any, name: str) -> bool | None:
    if value is None:
        return None
    if type(value) is bool:
        return value
    raise ValueError(f"{name} must be a boolean or None")


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _require_sequence(value: Any, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence")
    return value


def _require_str(value: Any, name: str) -> str:
    if type(value) is not str:
        raise ValueError(f"{name} must be a string")
    return value


def _require_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _require_real(value: Any, name: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    return float(value)


def _str_list(raw: Any, name: str) -> list[str]:
    items = _require_sequence(raw, name)
    return [_require_str(item, f"{name}[]") for item in items]


def _all_known(values: Sequence[bool | None]) -> bool | None:
    if not values:
        return None
    if any(value is False for value in values):
        return False
    if any(value is None for value in values):
        return None
    return True


def _finite_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    number = _require_real(value, name)
    return number if math.isfinite(number) else None


def _extrema_value(raw: Any, name: str) -> float | None:
    if raw is None:
        return None
    pair = _require_sequence(raw, name)
    if len(pair) != 2:
        raise ValueError(f"{name} must be a (value, index) pair or None")
    return _finite_float(pair[0], f"{name}[0]")


def _range_key(
    group: str, side: str, quantity: str, source: Sequence[str]
) -> tuple[str, str, str, tuple[str, ...]]:
    return (group, side, quantity, tuple(source))


def _design_from_qualification(qualification: Mapping[str, Any]) -> dict[str, Any]:
    design_map = _require_mapping(qualification.get("design"), "qualification.design")
    requirements = _require_mapping(
        design_map.get("requirements"), "qualification.design.requirements"
    )

    gates: dict[str, bool | None] = {}
    for gate in DESIGN_GATES:
        if gate not in requirements:
            raise ValueError(f"qualification.design.requirements missing gate {gate!r}")
        gates[gate] = _optional_bool(requirements[gate], f"design.gates.{gate}")

    status = design_map.get("status")
    if type(status) is not str or status not in DESIGN_STATUSES:
        raise ValueError(f"unsupported design qualification status: {status!r}")

    reasons = _str_list(design_map.get("reasons"), "qualification.design.reasons")
    return {"status": status, "reasons": reasons, "gates": gates}


def _optimization_from_qualification(qualification: Mapping[str, Any]) -> dict[str, Any]:
    opt_map = _require_mapping(qualification.get("optimization"), "qualification.optimization")
    status = opt_map.get("status")
    if type(status) is not str or status not in OPTIMIZATION_STATUSES:
        raise ValueError(f"unsupported optimization qualification status: {status!r}")

    reasons = _str_list(opt_map.get("reasons"), "qualification.optimization.reasons")
    deferred = _str_list(opt_map.get("deferred"), "qualification.optimization.deferred")
    return {"status": status, "reasons": reasons, "deferred": deferred}


def _quick_range_entry(record: Mapping[str, Any], code: str) -> dict[str, Any]:
    details = _require_mapping(record.get("details"), f"warning_records[{code}].details")
    stage = details.get("stage")
    if type(stage) is not str or stage not in _QUICK_RANGE_GROUPS:
        raise ValueError(f"unsupported quick design range stage: {stage!r}")
    group = _QUICK_RANGE_GROUPS[stage]
    suffix = _QUICK_RANGE_RECORD_SUFFIXES[code]

    bounds_raw = _require_sequence(
        details.get("bounds" + suffix),
        f"warning_records[{code}].details.bounds{suffix}",
    )
    if len(bounds_raw) != 2:
        raise ValueError(
            f"warning_records[{code}].details.bounds{suffix} must have 2 elements"
        )
    bounds = (
        _require_real(bounds_raw[0], f"warning_records[{code}].details.bounds{suffix}[0]"),
        _require_real(bounds_raw[1], f"warning_records[{code}].details.bounds{suffix}[1]"),
    )

    side = _require_str(details.get("side"), f"warning_records[{code}].details.side")
    quantity = _require_str(details.get("quantity"), f"warning_records[{code}].details.quantity")
    unit = _require_str(details.get("unit"), f"warning_records[{code}].details.unit")
    source = _str_list(details.get("source"), f"warning_records[{code}].details.source")
    shape = tuple(
        _require_int(dim, f"warning_records[{code}].details.shape[]")
        for dim in _require_sequence(
            details.get("shape"), f"warning_records[{code}].details.shape"
        )
    )

    min_key = "minimum" + suffix
    max_key = "maximum" + suffix
    if min_key not in details or max_key not in details:
        raise ValueError(f"warning_records[{code}].details missing {min_key!r} or {max_key!r}")
    raw_min = details[min_key]
    raw_max = details[max_key]
    if raw_min is None:
        minimum = None
    else:
        min_idx = tuple(
            _require_int(i, f"warning_records[{code}].details.minimum_index[]")
            for i in _require_sequence(
                details.get("minimum_index"), f"warning_records[{code}].details.minimum_index"
            )
        )
        minimum = (_require_real(raw_min, f"warning_records[{code}].details.{min_key}"), min_idx)
    if raw_max is None:
        maximum = None
    else:
        max_idx = tuple(
            _require_int(i, f"warning_records[{code}].details.maximum_index[]")
            for i in _require_sequence(
                details.get("maximum_index"), f"warning_records[{code}].details.maximum_index"
            )
        )
        maximum = (_require_real(raw_max, f"warning_records[{code}].details.{max_key}"), max_idx)

    sample: dict[str, Any] = {
        "captured": True,
        "side": side,
        "source": source,
        "quantity": quantity,
        "unit": unit,
        "shape": shape,
        "bounds": bounds,
        "minimum": minimum,
        "maximum": maximum,
        "low": _require_int(details.get("low"), f"warning_records[{code}].details.low"),
        "high": _require_int(details.get("high"), f"warning_records[{code}].details.high"),
        "size": _require_int(details.get("size"), f"warning_records[{code}].details.size"),
        "nonfinite": _require_int(
            details.get("nonfinite"), f"warning_records[{code}].details.nonfinite"
        ),
    }
    assessed = assess_range(sample)
    return _build_range_entry(
        kind="quick_design_row",
        group=group,
        side=side,
        quantity=quantity,
        source=source,
        status=str(assessed["status"]),
        sample=sample,
        assessed=assessed,
        exception_keys=set(),
    )


def _quick_design_claims(
    screening: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    for required in ("percase", "code", "details"):
        if required not in screening:
            raise ValueError(f"screening missing required Step 5E field {required!r}")

    candidate_code = screening["code"]
    if candidate_code is not None and type(candidate_code) is not str:
        raise ValueError("screening.code must be a string or None")

    record_codes: set[str] = set()
    if candidate_code is not None:
        record_codes.add(candidate_code)

    for rec in _require_sequence(screening["details"], "screening.details"):
        record = _require_mapping(rec, "screening.details[]")
        record_codes.add(_require_str(record.get("code"), "screening.details[].code"))

    percase = _require_sequence(screening["percase"], "screening.percase")
    exec_values: list[bool | None] = []
    conv_values: list[bool | None] = []
    ranges: list[dict[str, Any]] = []

    for entry_raw in percase:
        entry = _require_mapping(entry_raw, "screening.percase[]")
        for required in ("run_status", "acceptance_records", "warning_records"):
            if required not in entry:
                raise ValueError(
                    f"screening.percase[] missing required Step 5E field {required!r}"
                )

        run_status = _require_mapping(entry["run_status"], "screening.percase[].run_status")
        raw_exec = run_status.get("execution")
        if raw_exec is None:
            exec_values.append(None)
        elif type(raw_exec) is str:
            exec_values.append(raw_exec == "completed")
        else:
            raise ValueError("screening.percase[].run_status.execution must be a string or None")
        conv_values.append(
            _optional_bool(
                run_status.get("converged"), "screening.percase[].run_status.converged"
            )
        )

        for rec in _require_sequence(
            entry["acceptance_records"], "screening.percase[].acceptance_records"
        ):
            record = _require_mapping(rec, "screening.percase[].acceptance_records[]")
            record_codes.add(
                _require_str(record.get("code"), "screening.percase[].acceptance_records[].code")
            )

        for rec in _require_sequence(
            entry["warning_records"], "screening.percase[].warning_records"
        ):
            record = _require_mapping(rec, "screening.percase[].warning_records[]")
            code = _require_str(record.get("code"), "screening.percase[].warning_records[].code")
            record_codes.add(code)
            if code in _QUICK_RANGE_RECORD_SUFFIXES:
                ranges.append(_quick_range_entry(record, code))
            elif code in _UNSUPPORTED_QUICK_RANGE_CODES:
                raise ValueError(f"unsupported quick design range record code: {code!r}")

    execution = (
        False if (record_codes & _QUICK_EXECUTION_FAILURE_CODES) else _all_known(exec_values)
    )
    convergence = (
        False if (record_codes & _QUICK_CONVERGENCE_FAILURE_CODES) else _all_known(conv_values)
    )
    applicability: bool | None = (
        False if any(row["status"] in ("outside_limit", "invalid") for row in ranges) else None
    )
    metrics: bool | None = False if (record_codes & _QUICK_METRICS_FAILURE_CODES) else None

    gates = {
        "execution": execution,
        "convergence": convergence,
        "physical": None,
        "applicability": applicability,
        "metrics": metrics,
        "model_scope": None,
        "full_solve": None,
    }
    reasons = [gate for gate in DESIGN_GATES if gates[gate] is not True]
    design = {"status": "unverified", "reasons": reasons, "gates": gates}
    optimization = {"status": "unverified", "reasons": list(reasons), "deferred": []}
    return design, optimization, ranges


def _normalize_study_check(row_raw: Any) -> dict[str, Any]:
    row = _require_mapping(row_raw, "study_acceptance.extrapolation_checks[]")
    for required in (
        "group",
        "side",
        "quantity",
        "source",
        "status",
        "minimum",
        "maximum",
        "allowed_bounds",
    ):
        if required not in row:
            raise ValueError(f"study_acceptance.extrapolation_checks[] missing {required!r}")

    group = _require_str(row["group"], "study_acceptance.extrapolation_checks[].group")
    if group not in _RANGE_GROUPS:
        raise ValueError(f"unsupported range group: {group!r}")
    side = _require_str(row["side"], "study_acceptance.extrapolation_checks[].side")
    quantity = _require_str(row["quantity"], "study_acceptance.extrapolation_checks[].quantity")
    source = _str_list(row["source"], "study_acceptance.extrapolation_checks[].source")
    status = _require_str(row["status"], "study_acceptance.extrapolation_checks[].status")
    if status not in _RANGE_STATUSES:
        raise ValueError(f"unsupported range status: {status!r}")
    raw_unit = row.get("unit")
    if raw_unit is not None and type(raw_unit) is not str:
        raise ValueError("study_acceptance.extrapolation_checks[].unit must be a string or None")

    observed_min = _extrema_value(
        row["minimum"], "study_acceptance.extrapolation_checks[].minimum"
    )
    observed_max = _extrema_value(
        row["maximum"], "study_acceptance.extrapolation_checks[].maximum"
    )

    allowed_bounds = row["allowed_bounds"]
    if allowed_bounds is None:
        allowed_min = None
        allowed_max = None
    else:
        pair = _require_sequence(
            allowed_bounds, "study_acceptance.extrapolation_checks[].allowed_bounds"
        )
        if len(pair) != 2:
            raise ValueError(
                "study_acceptance.extrapolation_checks[].allowed_bounds must have 2 elements"
            )
        allowed_min = _finite_float(
            pair[0], "study_acceptance.extrapolation_checks[].allowed_bounds[0]"
        )
        allowed_max = _finite_float(
            pair[1], "study_acceptance.extrapolation_checks[].allowed_bounds[1]"
        )

    return {
        "group": group,
        "side": side,
        "quantity": quantity,
        "source": source,
        "status": status,
        "observed_min": observed_min,
        "observed_max": observed_max,
        "allowed_min": allowed_min,
        "allowed_max": allowed_max,
        "unit": raw_unit,
    }


def _study_from_acceptance(
    study_acceptance: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], set[tuple[str, str, str, tuple[str, ...]]]]:
    if study_acceptance is None:
        return {"accepted": None, "strict_passed": None, "exception": "none", "checks": []}, set()

    for required in ("passed", "strict_passed", "nu_re_extrapolated", "extrapolation_checks"):
        if required not in study_acceptance:
            raise ValueError(f"study_acceptance missing required field {required!r}")

    accepted = _optional_bool(study_acceptance["passed"], "study_acceptance.passed")
    strict_passed = _optional_bool(
        study_acceptance["strict_passed"], "study_acceptance.strict_passed"
    )
    extrapolated = _optional_bool(
        study_acceptance["nu_re_extrapolated"],
        "study_acceptance.nu_re_extrapolated",
    )

    raw_checks = _require_sequence(
        study_acceptance["extrapolation_checks"], "study_acceptance.extrapolation_checks"
    )
    checks = [_normalize_study_check(row) for row in raw_checks]

    exceptions: list[dict[str, Any]] = []
    if extrapolated is True:
        nu_checks = [row for row in checks if not (row["source"] and row["source"][0] == "df-experimental")]
        exceptions.append({
            "kind": "nu_re_extrapolation",
            "checks": nu_checks,
            "flags": [],
        })

    if accepted is True and strict_passed is False:
        raw_speed = study_acceptance.get("df_speed_admission")
        if raw_speed is not None:
            speed_map = _require_mapping(raw_speed, "study_acceptance.df_speed_admission")
            if _optional_bool(speed_map.get("passed"), "study_acceptance.df_speed_admission.passed") is True:
                raw_speed_checks = _require_sequence(
                    speed_map.get("admitted_checks", ()),
                    "study_acceptance.df_speed_admission.admitted_checks",
                )
                speed_checks = [_normalize_study_check(row) for row in raw_speed_checks]
                speed_flags = _str_list(
                    speed_map.get("admitted_flags", ()),
                    "study_acceptance.df_speed_admission.admitted_flags",
                )
                exceptions.append({
                    "kind": "df_speed_admission",
                    "checks": speed_checks,
                    "flags": speed_flags,
                })

        raw_transfer = study_acceptance.get("calibration_transfer")
        if raw_transfer is not None:
            transfer_map = _require_mapping(raw_transfer, "study_acceptance.calibration_transfer")
            if _optional_bool(transfer_map.get("passed"), "study_acceptance.calibration_transfer.passed") is True:
                transfer_flags = _str_list(
                    transfer_map.get("admitted_flags", ()),
                    "study_acceptance.calibration_transfer.admitted_flags",
                )
                exceptions.append({
                    "kind": "calibration_transfer",
                    "checks": [],
                    "flags": transfer_flags,
                })

    if not exceptions:
        exception = "none"
    elif len(exceptions) == 1:
        exception = str(exceptions[0]["kind"])
    else:
        exception = "multiple"

    exception_keys: set[tuple[str, str, str, tuple[str, ...]]] = set()
    for entry in exceptions:
        for row in entry["checks"]:
            exception_keys.add(_range_key(row["group"], row["side"], row["quantity"], row["source"]))

    study: dict[str, Any] = {
        "accepted": accepted,
        "strict_passed": strict_passed,
        "exception": exception,
        "checks": checks,
    }
    if exceptions:
        study["exceptions"] = exceptions
    return study, exception_keys


def _flatten_evidence(
    applicability_evidence: Any,
) -> list[tuple[str, Mapping[str, Any]]]:
    if applicability_evidence is None:
        return []
    if not isinstance(applicability_evidence, Mapping):
        raise TypeError("applicability_evidence must be a mapping or None")
    if applicability_evidence.get("version") != "applicability_evidence_v1":
        raise ValueError(
            "unsupported applicability evidence version: "
            f"{applicability_evidence.get('version')!r}"
        )
    rows: list[tuple[str, Mapping[str, Any]]] = []
    for group in _RANGE_GROUPS:
        if group not in applicability_evidence:
            raise ValueError(f"applicability_evidence missing group {group!r}")
        entries = _require_sequence(
            applicability_evidence[group], f"applicability_evidence.{group}"
        )
        for sample in entries:
            rows.append((group, _require_mapping(sample, f"applicability_evidence.{group}[]")))
    return rows


def _pair_checks_and_evidence(
    checks: Sequence[Mapping[str, Any]],
    evidence_rows: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    has_evidence: bool,
) -> list[tuple[Mapping[str, Any], Mapping[str, Any] | None]]:
    if not has_evidence:
        return [(check, None) for check in checks]

    if len(evidence_rows) != len(checks):
        raise ValueError(
            "applicability_evidence length does not match qualification.applicability.checks"
        )

    paired: list[tuple[Mapping[str, Any], Mapping[str, Any] | None]] = []
    for check, (group, sample) in zip(checks, evidence_rows, strict=True):
        check_key = _range_key(
            _require_str(check.get("group"), "qualification.applicability.checks[].group"),
            _require_str(check.get("side"), "qualification.applicability.checks[].side"),
            _require_str(check.get("quantity"), "qualification.applicability.checks[].quantity"),
            _str_list(check.get("source"), "qualification.applicability.checks[].source"),
        )
        sample_key = _range_key(
            group,
            _require_str(sample.get("side"), "applicability_evidence.side"),
            _require_str(sample.get("quantity"), "applicability_evidence.quantity"),
            _str_list(sample.get("source"), "applicability_evidence.source"),
        )
        if check_key != sample_key:
            raise ValueError(
                "applicability_evidence does not match qualification.applicability.checks"
            )
        paired.append((check, sample))
    return paired


def _build_range_entry(
    *,
    kind: str,
    group: str,
    side: str,
    quantity: str,
    source: list[str],
    status: str,
    sample: Mapping[str, Any] | None,
    assessed: Mapping[str, Any] | None,
    exception_keys: set[tuple[str, str, str, tuple[str, ...]]],
) -> dict[str, Any]:
    if group not in _RANGE_GROUPS:
        raise ValueError(f"unsupported range group: {group!r}")
    if status not in _RANGE_STATUSES:
        raise ValueError(f"unsupported range status: {status!r}")

    observed_min: float | None = None
    observed_max: float | None = None
    allowed_min: float | None = None
    allowed_max: float | None = None
    unit: str | None = None

    if sample is None:
        bounds_status = "not_recorded"
    else:
        if assessed is None:
            assessed = assess_range(sample)
        raw_unit = sample.get("unit")
        if raw_unit is not None and type(raw_unit) is not str:
            raise ValueError("applicability_evidence.unit must be a string or None")
        unit = raw_unit
        if sample.get("captured") is True:
            bounds_status = "recorded"
            observed_min = _extrema_value(sample.get("minimum"), "applicability_evidence.minimum")
            observed_max = _extrema_value(sample.get("maximum"), "applicability_evidence.maximum")
            allowed_bounds = assessed.get("allowed_bounds")
            if allowed_bounds is not None:
                allowed_min = _finite_float(allowed_bounds[0], "allowed_bounds[0]")
                allowed_max = _finite_float(allowed_bounds[1], "allowed_bounds[1]")
        else:
            bounds_status = "unavailable"

    study_exception = (
        kind == "bo_condition"
        and status == "outside_limit"
        and _range_key(group, side, quantity, source) in exception_keys
    )
    extrapolated = status == "within_margin" or study_exception

    return {
        "group": group,
        "side": side,
        "quantity": quantity,
        "source": source,
        "status": status,
        "observed_min": observed_min,
        "observed_max": observed_max,
        "allowed_min": allowed_min,
        "allowed_max": allowed_max,
        "unit": unit,
        "bounds_status": bounds_status,
        "extrapolated": extrapolated,
        "study_exception": study_exception,
    }


def _build_ranges(
    *,
    kind: str,
    qualification: Mapping[str, Any] | None,
    applicability_evidence: Mapping[str, Any] | None,
    exception_keys: set[tuple[str, str, str, tuple[str, ...]]],
) -> list[dict[str, Any]]:
    if qualification:
        app_section = _require_mapping(
            qualification.get("applicability"), "qualification.applicability"
        )
        if "checks" not in app_section:
            # Native evaluate_qualification omits "checks" only on its failed+reason catch path.
            reason = app_section.get("reason")
            if (
                app_section.get("status") == "failed"
                and app_section.get("passed") is False
                and type(reason) is str
                and bool(reason.strip())
            ):
                return []
            raise ValueError("qualification.applicability missing 'checks'")
        raw_checks = _require_sequence(
            app_section["checks"], "qualification.applicability.checks"
        )
        checks = [
            _require_mapping(row, "qualification.applicability.checks[]") for row in raw_checks
        ]
        evidence_rows = _flatten_evidence(applicability_evidence)
        paired = _pair_checks_and_evidence(
            checks, evidence_rows, has_evidence=(applicability_evidence is not None)
        )
        return [
            _build_range_entry(
                kind=kind,
                group=_require_str(check.get("group"), "qualification.applicability.checks[].group"),
                side=_require_str(check.get("side"), "qualification.applicability.checks[].side"),
                quantity=_require_str(
                    check.get("quantity"), "qualification.applicability.checks[].quantity"
                ),
                source=_str_list(
                    check.get("source"), "qualification.applicability.checks[].source"
                ),
                status=_require_str(
                    check.get("status"), "qualification.applicability.checks[].status"
                ),
                sample=sample,
                assessed=None,
                exception_keys=exception_keys,
            )
            for check, sample in paired
        ]

    evidence_rows = _flatten_evidence(applicability_evidence)
    if evidence_rows:
        ranges: list[dict[str, Any]] = []
        for group, sample in evidence_rows:
            assessed = assess_range(sample)
            ranges.append(
                _build_range_entry(
                    kind=kind,
                    group=group,
                    side=_require_str(sample.get("side"), "applicability_evidence.side"),
                    quantity=_require_str(
                        sample.get("quantity"), "applicability_evidence.quantity"
                    ),
                    source=_str_list(sample.get("source"), "applicability_evidence.source"),
                    status=str(assessed["status"]),
                    sample=sample,
                    assessed=assessed,
                    exception_keys=exception_keys,
                )
            )
        return ranges

    return []


def claim_fields(
    kind: str,
    qualification: Mapping[str, Any] | None = None,
    *,
    applicability_evidence: Mapping[str, Any] | None = None,
    study_acceptance: Mapping[str, Any] | None = None,
    screening: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return independent claim fields from stored verdicts and evidence.

    This function maps recorded verdicts without changes and computes no
    physics. Supported ``kind`` values are ``"run"``, ``"bo_condition"``,
    and ``"quick_design_row"``.
    """
    if kind not in CLAIM_KINDS:
        raise ValueError(f"unsupported claim kind: {kind!r}")
    if study_acceptance is not None and kind != "bo_condition":
        raise ValueError("study_acceptance applies only to bo_condition claims")
    if screening is not None and kind != "quick_design_row":
        raise ValueError("screening applies only to quick_design_row claims")
    if qualification is not None and not isinstance(qualification, Mapping):
        raise TypeError("qualification must be a mapping or None")
    if study_acceptance is not None and not isinstance(study_acceptance, Mapping):
        raise TypeError("study_acceptance must be a mapping or None")
    if screening is not None and not isinstance(screening, Mapping):
        raise TypeError("screening must be a mapping or None")
    if kind == "quick_design_row":
        if qualification is not None:
            raise ValueError(
                "quick_design_row does not accept qualification; use kind='run' for field results"
            )
        if applicability_evidence is not None:
            raise ValueError("quick_design_row does not accept applicability_evidence")
        if screening is None:
            raise ValueError("quick_design_row requires a Step 5E screening row")

    if qualification and qualification.get("definition") != "result_qualification_v1":
        raise ValueError(
            f"unsupported qualification definition: {qualification.get('definition')!r}"
        )

    exception_keys: set[tuple[str, str, str, tuple[str, ...]]] = set()
    study: dict[str, Any] | None = None
    if kind == "bo_condition":
        study, exception_keys = _study_from_acceptance(study_acceptance)

    if kind == "quick_design_row":
        assert screening is not None
        design, optimization, ranges = _quick_design_claims(screening)
    elif qualification:
        design = _design_from_qualification(qualification)
        optimization = _optimization_from_qualification(qualification)
        ranges = _build_ranges(
            kind=kind,
            qualification=qualification,
            applicability_evidence=applicability_evidence,
            exception_keys=exception_keys,
        )
    else:
        design = {
            "status": "unverified",
            "reasons": [],
            "gates": {gate: None for gate in DESIGN_GATES},
        }
        optimization = {"status": "unverified", "reasons": [], "deferred": []}
        ranges = _build_ranges(
            kind=kind,
            qualification=None,
            applicability_evidence=applicability_evidence,
            exception_keys=exception_keys,
        )

    output: dict[str, Any] = {
        "design": design,
        "optimization": optimization,
    }
    if study is not None:
        output["study"] = study
    output.update(
        {
            "ranges": ranges,
            "extrapolated": any(row["extrapolated"] for row in ranges),
            "screening": kind == "quick_design_row",
            "experimental_validation": EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
        }
    )
    return output
