from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from tm1.physical_models.range_policy import assess_range

CLAIM_KINDS: tuple[str, ...] = ("run", "bo_condition", "quick_design_row")
DESIGN_GATES: tuple[str, ...] = (
    "execution", "convergence", "physical", "applicability", "metrics", "model_scope", "full_solve",
)
DESIGN_STATUSES: tuple[str, ...] = ("eligible", "rejected", "unverified")
OPTIMIZATION_STATUSES: tuple[str, ...] = ("passed", "failed", "unverified")
EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED = "not_established"
_RANGE_GROUPS: tuple[str, ...] = ("inlet", "final")
_RANGE_STATUSES: frozenset[str] = frozenset({
    "within_original", "within_margin", "outside_limit", "invalid", "unavailable", "domain_rule_required",
})
_QUICK_EXECUTION_FAILURE_CODES = frozenset({"quick.water_invalid_final", "quick.water_search_exhausted"})
_QUICK_CONVERGENCE_FAILURE_CODES = frozenset({"quick.not_converged_final", "quick.water_invalid_final", "quick.thermal_budget"})
_QUICK_METRICS_FAILURE_CODES = frozenset({"quick.nonfinite_final"})
_QUICK_RANGE_RECORD_SUFFIXES = {"property.temperature_range": "_K", "nu.re_range": ""}
_UNSUPPORTED_QUICK_RANGE_CODES = frozenset({"geometry.fit_range", "df.extrapolation", "nu.pr_range"})
_QUICK_RANGE_GROUPS = {
    "design-dp-inlet": "inlet", "design-inlet-pass": "inlet",
    "design-mean-pass": "final", "design-nu-representative-pr": "final",
}


def _opt_bool(v: Any, name: str) -> bool | None:
    if v is None or type(v) is bool:
        return v
    raise ValueError(f"{name} must be a boolean or None")


def _req_map(v: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(v, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return v


def _req_seq(v: Any, name: str) -> Sequence[Any]:
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence):
        raise ValueError(f"{name} must be a sequence")
    return v


def _req_str(v: Any, name: str) -> str:
    if type(v) is not str:
        raise ValueError(f"{name} must be a string")
    return v


def _req_int(v: Any, name: str) -> int:
    if type(v) is not int:
        raise ValueError(f"{name} must be an integer")
    return v


def _req_real(v: Any, name: str) -> float:
    if type(v) is bool or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be a real number")
    return float(v)


def _str_list(raw: Any, name: str) -> list[str]:
    return [_req_str(x, f"{name}[]") for x in _req_seq(raw, name)]


def _finite_float(v: Any, name: str) -> float | None:
    if v is None:
        return None
    n = _req_real(v, name)
    return n if math.isfinite(n) else None


def _extrema_value(raw: Any, name: str) -> float | None:
    if raw is None:
        return None
    pair = _req_seq(raw, name)
    if len(pair) != 2:
        raise ValueError(f"{name} must be a (value, index) pair or None")
    return _finite_float(pair[0], f"{name}[0]")


def _range_key(group: str, side: str, quantity: str, source: Sequence[str]) -> tuple[str, str, str, tuple[str, ...]]:
    return (group, side, quantity, tuple(source))


def _design_from_qualification(q: Mapping[str, Any]) -> dict[str, Any]:
    dm = _req_map(q.get("design"), "qualification.design")
    req = _req_map(dm.get("requirements"), "qualification.design.requirements")
    gates = {}
    for g in DESIGN_GATES:
        if g not in req:
            raise ValueError(f"qualification.design.requirements missing gate {g!r}")
        gates[g] = _opt_bool(req[g], f"design.gates.{g}")
    status = dm.get("status")
    if type(status) is not str or status not in DESIGN_STATUSES:
        raise ValueError(f"unsupported design qualification status: {status!r}")
    return {"status": status, "reasons": _str_list(dm.get("reasons"), "qualification.design.reasons"), "gates": gates}


def _optimization_from_qualification(q: Mapping[str, Any]) -> dict[str, Any]:
    om = _req_map(q.get("optimization"), "qualification.optimization")
    status = om.get("status")
    if type(status) is not str or status not in OPTIMIZATION_STATUSES:
        raise ValueError(f"unsupported optimization qualification status: {status!r}")
    return {
        "status": status,
        "reasons": _str_list(om.get("reasons"), "qualification.optimization.reasons"),
        "deferred": _str_list(om.get("deferred"), "qualification.optimization.deferred"),
    }


def _quick_range_entry(record: Mapping[str, Any], code: str) -> dict[str, Any]:
    pfx = f"warning_records[{code}].details"
    details = _req_map(record.get("details"), pfx)
    stage = details.get("stage")
    if type(stage) is not str or stage not in _QUICK_RANGE_GROUPS:
        raise ValueError(f"unsupported quick design range stage: {stage!r}")
    sfx = _QUICK_RANGE_RECORD_SUFFIXES[code]
    braw = _req_seq(details.get("bounds" + sfx), f"{pfx}.bounds{sfx}")
    if len(braw) != 2:
        raise ValueError(f"{pfx}.bounds{sfx} must have 2 elements")
    bounds = (_req_real(braw[0], f"{pfx}.bounds{sfx}[0]"), _req_real(braw[1], f"{pfx}.bounds{sfx}[1]"))
    side = _req_str(details.get("side"), f"{pfx}.side")
    quantity = _req_str(details.get("quantity"), f"{pfx}.quantity")
    unit = _req_str(details.get("unit"), f"{pfx}.unit")
    source = _str_list(details.get("source"), f"{pfx}.source")
    shape = tuple(_req_int(d, f"{pfx}.shape[]") for d in _req_seq(details.get("shape"), f"{pfx}.shape"))
    min_k, max_k = "minimum" + sfx, "maximum" + sfx
    if min_k not in details or max_k not in details:
        raise ValueError(f"{pfx} missing {min_k!r} or {max_k!r}")

    def _bound_pair(key: str, idx_key: str):
        raw = details[key]
        if raw is None:
            return None
        idx = tuple(_req_int(i, f"{pfx}.{idx_key}[]") for i in _req_seq(details.get(idx_key), f"{pfx}.{idx_key}"))
        return (_req_real(raw, f"{pfx}.{key}"), idx)

    sample: dict[str, Any] = {
        "captured": True, "side": side, "source": source, "quantity": quantity, "unit": unit,
        "shape": shape, "bounds": bounds,
        "minimum": _bound_pair(min_k, "minimum_index"),
        "maximum": _bound_pair(max_k, "maximum_index"),
        "low": _req_int(details.get("low"), f"{pfx}.low"),
        "high": _req_int(details.get("high"), f"{pfx}.high"),
        "size": _req_int(details.get("size"), f"{pfx}.size"),
        "nonfinite": _req_int(details.get("nonfinite"), f"{pfx}.nonfinite"),
    }
    assessed = assess_range(sample)
    return _build_range_entry(
        kind="quick_design_row", group=_QUICK_RANGE_GROUPS[stage], side=side, quantity=quantity,
        source=source, status=str(assessed["status"]), sample=sample, assessed=assessed, exception_keys=set(),
    )


def _quick_design_claims(screening: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    for req in ("percase", "code", "details"):
        if req not in screening:
            raise ValueError(f"screening missing required Step 5E field {req!r}")
    candidate_code = screening["code"]
    if candidate_code is not None and type(candidate_code) is not str:
        raise ValueError("screening.code must be a string or None")
    record_codes: set[str] = {candidate_code} if candidate_code is not None else set()
    for rec in _req_seq(screening["details"], "screening.details"):
        record_codes.add(_req_str(_req_map(rec, "screening.details[]").get("code"), "screening.details[].code"))

    exec_vals: list[bool | None] = []
    conv_vals: list[bool | None] = []
    ranges: list[dict[str, Any]] = []
    for entry_raw in _req_seq(screening["percase"], "screening.percase"):
        entry = _req_map(entry_raw, "screening.percase[]")
        for req in ("run_status", "acceptance_records", "warning_records"):
            if req not in entry:
                raise ValueError(f"screening.percase[] missing required Step 5E field {req!r}")
        rs = _req_map(entry["run_status"], "screening.percase[].run_status")
        raw_exec = rs.get("execution")
        if raw_exec is None:
            exec_vals.append(None)
        elif type(raw_exec) is str:
            exec_vals.append(raw_exec == "completed")
        else:
            raise ValueError("screening.percase[].run_status.execution must be a string or None")
        conv_vals.append(_opt_bool(rs.get("converged"), "screening.percase[].run_status.converged"))
        for rec in _req_seq(entry["acceptance_records"], "screening.percase[].acceptance_records"):
            record_codes.add(_req_str(_req_map(rec, "screening.percase[].acceptance_records[]").get("code"), "code"))
        for rec in _req_seq(entry["warning_records"], "screening.percase[].warning_records"):
            rmap = _req_map(rec, "screening.percase[].warning_records[]")
            code = _req_str(rmap.get("code"), "screening.percase[].warning_records[].code")
            record_codes.add(code)
            if code in _QUICK_RANGE_RECORD_SUFFIXES:
                ranges.append(_quick_range_entry(rmap, code))
            elif code in _UNSUPPORTED_QUICK_RANGE_CODES:
                raise ValueError(f"unsupported quick design range record code: {code!r}")

    def _all_known(vals: Sequence[bool | None]) -> bool | None:
        if not vals:
            return None
        return False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)

    gates = {
        "execution": False if (record_codes & _QUICK_EXECUTION_FAILURE_CODES) else _all_known(exec_vals),
        "convergence": False if (record_codes & _QUICK_CONVERGENCE_FAILURE_CODES) else _all_known(conv_vals),
        "physical": None,
        "applicability": False if any(r["status"] in ("outside_limit", "invalid") for r in ranges) else None,
        "metrics": False if (record_codes & _QUICK_METRICS_FAILURE_CODES) else None,
        "model_scope": None,
        "full_solve": None,
    }
    reasons = [g for g in DESIGN_GATES if gates[g] is not True]
    return (
        {"status": "unverified", "reasons": reasons, "gates": gates},
        {"status": "unverified", "reasons": list(reasons), "deferred": []},
        ranges,
    )


def _normalize_study_check(row_raw: Any) -> dict[str, Any]:
    pfx = "study_acceptance.extrapolation_checks[]"
    row = _req_map(row_raw, pfx)
    for req in ("group", "side", "quantity", "source", "status", "minimum", "maximum", "allowed_bounds"):
        if req not in row:
            raise ValueError(f"{pfx} missing {req!r}")
    group = _req_str(row["group"], f"{pfx}.group")
    if group not in _RANGE_GROUPS:
        raise ValueError(f"unsupported range group: {group!r}")
    status = _req_str(row["status"], f"{pfx}.status")
    if status not in _RANGE_STATUSES:
        raise ValueError(f"unsupported range status: {status!r}")
    raw_unit = row.get("unit")
    if raw_unit is not None and type(raw_unit) is not str:
        raise ValueError(f"{pfx}.unit must be a string or None")
    ab = row["allowed_bounds"]
    if ab is None:
        a_min, a_max = None, None
    else:
        pair = _req_seq(ab, f"{pfx}.allowed_bounds")
        if len(pair) != 2:
            raise ValueError(f"{pfx}.allowed_bounds must have 2 elements")
        a_min = _finite_float(pair[0], f"{pfx}.allowed_bounds[0]")
        a_max = _finite_float(pair[1], f"{pfx}.allowed_bounds[1]")
    return {
        "group": group, "side": _req_str(row["side"], f"{pfx}.side"),
        "quantity": _req_str(row["quantity"], f"{pfx}.quantity"),
        "source": _str_list(row["source"], f"{pfx}.source"), "status": status,
        "observed_min": _extrema_value(row["minimum"], f"{pfx}.minimum"),
        "observed_max": _extrema_value(row["maximum"], f"{pfx}.maximum"),
        "allowed_min": a_min, "allowed_max": a_max, "unit": raw_unit,
    }


def _study_from_acceptance(sa: Mapping[str, Any] | None) -> tuple[dict[str, Any], set[tuple[str, str, str, tuple[str, ...]]]]:
    if sa is None:
        return {"accepted": None, "strict_passed": None, "exception": "none", "checks": []}, set()
    for req in ("passed", "strict_passed", "nu_re_extrapolated", "extrapolation_checks"):
        if req not in sa:
            raise ValueError(f"study_acceptance missing required field {req!r}")
    accepted = _opt_bool(sa["passed"], "study_acceptance.passed")
    strict_passed = _opt_bool(sa["strict_passed"], "study_acceptance.strict_passed")
    extrap = _opt_bool(sa["nu_re_extrapolated"], "study_acceptance.nu_re_extrapolated")
    checks = [_normalize_study_check(r) for r in _req_seq(sa["extrapolation_checks"], "study_acceptance.extrapolation_checks")]
    exceptions: list[dict[str, Any]] = []
    if extrap is True:
        exceptions.append({"kind": "nu_re_extrapolation", "checks": [r for r in checks if not (r["source"] and r["source"][0] == "df-experimental")], "flags": []})
    if accepted is True and strict_passed is False:
        for key, has_checks in (("df_speed_admission", True), ("calibration_transfer", False)):
            raw = sa.get(key)
            if raw is not None:
                m = _req_map(raw, f"study_acceptance.{key}")
                if _opt_bool(m.get("passed"), f"study_acceptance.{key}.passed") is True:
                    exceptions.append({
                        "kind": key,
                        "checks": [_normalize_study_check(r) for r in _req_seq(m.get("admitted_checks", ()), f"{key}.admitted_checks")] if has_checks else [],
                        "flags": _str_list(m.get("admitted_flags", ()), f"{key}.admitted_flags"),
                    })
    exc_label = "none" if not exceptions else (str(exceptions[0]["kind"]) if len(exceptions) == 1 else "multiple")
    exc_keys = {_range_key(r["group"], r["side"], r["quantity"], r["source"]) for e in exceptions for r in e["checks"]}
    study: dict[str, Any] = {"accepted": accepted, "strict_passed": strict_passed, "exception": exc_label, "checks": checks}
    if exceptions:
        study["exceptions"] = exceptions
    return study, exc_keys


def _flatten_evidence(ev: Any) -> list[tuple[str, Mapping[str, Any]]]:
    if ev is None:
        return []
    if not isinstance(ev, Mapping):
        raise TypeError("applicability_evidence must be a mapping or None")
    if ev.get("version") != "applicability_evidence_v1":
        raise ValueError(f"unsupported applicability evidence version: {ev.get('version')!r}")
    rows: list[tuple[str, Mapping[str, Any]]] = []
    for g in _RANGE_GROUPS:
        if g not in ev:
            raise ValueError(f"applicability_evidence missing group {g!r}")
        for sample in _req_seq(ev[g], f"applicability_evidence.{g}"):
            rows.append((g, _req_map(sample, f"applicability_evidence.{g}[]")))
    return rows


def _build_range_entry(
    *, kind: str, group: str, side: str, quantity: str, source: list[str], status: str,
    sample: Mapping[str, Any] | None, assessed: Mapping[str, Any] | None,
    exception_keys: set[tuple[str, str, str, tuple[str, ...]]],
) -> dict[str, Any]:
    if group not in _RANGE_GROUPS:
        raise ValueError(f"unsupported range group: {group!r}")
    if status not in _RANGE_STATUSES:
        raise ValueError(f"unsupported range status: {status!r}")
    obs_min = obs_max = allow_min = allow_max = unit = None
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
            obs_min = _extrema_value(sample.get("minimum"), "applicability_evidence.minimum")
            obs_max = _extrema_value(sample.get("maximum"), "applicability_evidence.maximum")
            ab = assessed.get("allowed_bounds")
            if ab is not None:
                allow_min = _finite_float(ab[0], "allowed_bounds[0]")
                allow_max = _finite_float(ab[1], "allowed_bounds[1]")
        else:
            bounds_status = "unavailable"
    study_exc = kind == "bo_condition" and status == "outside_limit" and _range_key(group, side, quantity, source) in exception_keys
    return {
        "group": group, "side": side, "quantity": quantity, "source": source, "status": status,
        "observed_min": obs_min, "observed_max": obs_max, "allowed_min": allow_min, "allowed_max": allow_max,
        "unit": unit, "bounds_status": bounds_status, "extrapolated": status == "within_margin" or study_exc,
        "study_exception": study_exc,
    }


def _build_ranges(*, kind: str, qualification: Mapping[str, Any] | None, applicability_evidence: Mapping[str, Any] | None,
                  exception_keys: set[tuple[str, str, str, tuple[str, ...]]]) -> list[dict[str, Any]]:
    ev_rows = _flatten_evidence(applicability_evidence)
    if qualification:
        app = _req_map(qualification.get("applicability"), "qualification.applicability")
        if "checks" not in app:
            reason = app.get("reason")
            if app.get("status") == "failed" and app.get("passed") is False and type(reason) is str and reason.strip():
                return []
            raise ValueError("qualification.applicability missing 'checks'")
        checks = [_req_map(r, "qualification.applicability.checks[]") for r in _req_seq(app["checks"], "qualification.applicability.checks")]
        if applicability_evidence is not None:
            if len(ev_rows) != len(checks):
                raise ValueError("applicability_evidence length does not match qualification.applicability.checks")
            paired = []
            for chk, (grp, smp) in zip(checks, ev_rows, strict=True):
                ck = _range_key(_req_str(chk.get("group"), "group"), _req_str(chk.get("side"), "side"),
                                _req_str(chk.get("quantity"), "quantity"), _str_list(chk.get("source"), "source"))
                sk = _range_key(grp, _req_str(smp.get("side"), "side"),
                                _req_str(smp.get("quantity"), "quantity"), _str_list(smp.get("source"), "source"))
                if ck != sk:
                    raise ValueError("applicability_evidence does not match qualification.applicability.checks")
                paired.append((chk, smp))
        else:
            paired = [(chk, None) for chk in checks]
        return [
            _build_range_entry(
                kind=kind, group=_req_str(chk.get("group"), "group"), side=_req_str(chk.get("side"), "side"),
                quantity=_req_str(chk.get("quantity"), "quantity"), source=_str_list(chk.get("source"), "source"),
                status=_req_str(chk.get("status"), "status"), sample=smp, assessed=None, exception_keys=exception_keys,
            )
            for chk, smp in paired
        ]
    return [
        _build_range_entry(
            kind=kind, group=grp, side=_req_str(smp.get("side"), "side"),
            quantity=_req_str(smp.get("quantity"), "quantity"), source=_str_list(smp.get("source"), "source"),
            status=str((assessed := assess_range(smp))["status"]), sample=smp, assessed=assessed,
            exception_keys=exception_keys,
        )
        for grp, smp in ev_rows
    ]


def claim_fields(
    kind: str,
    qualification: Mapping[str, Any] | None = None,
    *,
    applicability_evidence: Mapping[str, Any] | None = None,
    study_acceptance: Mapping[str, Any] | None = None,
    screening: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if kind not in CLAIM_KINDS:
        raise ValueError(f"unsupported claim kind: {kind!r}")
    if study_acceptance is not None and kind != "bo_condition":
        raise ValueError("study_acceptance applies only to bo_condition claims")
    if screening is not None and kind != "quick_design_row":
        raise ValueError("screening applies only to quick_design_row claims")
    for obj, label in ((qualification, "qualification"), (study_acceptance, "study_acceptance"), (screening, "screening")):
        if obj is not None and not isinstance(obj, Mapping):
            raise TypeError(f"{label} must be a mapping or None")
    if kind == "quick_design_row":
        if qualification is not None:
            raise ValueError("quick_design_row does not accept qualification; use kind='run' for field results")
        if applicability_evidence is not None:
            raise ValueError("quick_design_row does not accept applicability_evidence")
        if screening is None:
            raise ValueError("quick_design_row requires a Step 5E screening row")
    if qualification and qualification.get("definition") != "result_qualification_v1":
        raise ValueError(f"unsupported qualification definition: {qualification.get('definition')!r}")

    exc_keys: set[tuple[str, str, str, tuple[str, ...]]] = set()
    study = None
    if kind == "bo_condition":
        study, exc_keys = _study_from_acceptance(study_acceptance)

    if kind == "quick_design_row":
        assert screening is not None
        design, optimization, ranges = _quick_design_claims(screening)
    elif qualification:
        design = _design_from_qualification(qualification)
        optimization = _optimization_from_qualification(qualification)
        ranges = _build_ranges(kind=kind, qualification=qualification, applicability_evidence=applicability_evidence, exception_keys=exc_keys)
    else:
        design = {"status": "unverified", "reasons": [], "gates": {g: None for g in DESIGN_GATES}}
        optimization = {"status": "unverified", "reasons": [], "deferred": []}
        ranges = _build_ranges(kind=kind, qualification=None, applicability_evidence=applicability_evidence, exception_keys=exc_keys)

    output: dict[str, Any] = {"design": design, "optimization": optimization}
    if study is not None:
        output["study"] = study
    output.update({
        "ranges": ranges,
        "extrapolated": any(r["extrapolated"] for r in ranges),
        "screening": kind == "quick_design_row",
        "experimental_validation": EXPERIMENTAL_VALIDATION_NOT_ESTABLISHED,
    })
    return output
