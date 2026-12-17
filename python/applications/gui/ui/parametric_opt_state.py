"""View-model adapter for parametric 3D Bayesian optimization records."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

from tm1.applications.optimization import optimization_job as study
from tm1.applications.optimization.parametric_fine_check import (
    DEFAULT_CONSECUTIVE_FAILURE_STOP, PARAMETRIC_OPTIMIZATION_FORMAT,
    POINT_VERIFICATION_STATUSES, RECOMMENDATION_LABELS_ZH,
)
from tm1.applications.optimization.parametric_optimizer import (
    DEFAULT_BO_FAILURE_MODEL, SOBOL_FAILURE_MODEL, _FAILURE_KINDS,
)
from tm1.model_configs.model_parameters import air_pressure_limit_error_zh, load_preparation_df_parameters
from tm1.postprocess.verification_policy import FINE_DP_METRIC_TOL, FINE_METRIC_TOL, PER_SIDE_ACCURACY_STATEMENT

from .design_peek import ConditionCell, FrontListItem, ObjectiveCell, SelectedDesignData, SpecRow
from .pareto_view import ParetoPoint
from .readout_strip import ReadoutItem, ReadoutNotice
from .symbols import signed, val_unit
from .window_config import LINE_EDITS

FAILURE_KIND_LABELS_ZH: dict[str, str] = {
    "choked_flow": "窒息", "water_state": "水相异常", "not_converged": "未收敛",
    "applicability": "适用域拒入", "preparation": "前处理失败", "other": "其他",
}
assert set(FAILURE_KIND_LABELS_ZH) == set(_FAILURE_KINDS)

POINT_VERIFICATION_LABELS_ZH: dict[str, str] = {
    "passed_formal": "细网通过（正式）", "passed_exploration": "细网通过（探索）",
    "pending_fine_check": "待核", "flipped": "细网翻转",
    "fine_failed_physical": "细网求解失败", "fine_missing_or_corrupt": "细网证据异常",
}
assert set(POINT_VERIFICATION_LABELS_ZH) == set(POINT_VERIFICATION_STATUSES)

_FAILURE_MODEL_LABELS_ZH: dict[str, str] = {DEFAULT_BO_FAILURE_MODEL: "高斯过程失败模型", SOBOL_FAILURE_MODEL: "未启用"}
_PARAM_SHORT = {
    "L_dom_m": ("长度 L", "m"), "H_dom_m": ("高度 H", "m"), "Lz_m": ("深度 Lz", "m"),
    "L_cell_mm": ("胞元 L", "mm"), "t_wall_mm": ("壁厚 t", "mm"),
    "w_frac": ("端口宽比", ""), "in_ctr_frac": ("入口中心", ""), "out_ctr_frac": ("出口中心", ""),
}


@dataclass(frozen=True)
class PointBadge:
    """Display metadata for one verification or recommendation status badge."""
    status: str
    label: str
    tone: str
    weight: int
    bold: bool


@dataclass(frozen=True)
class ParametricAxisSpec:
    """Plot mode, axis labels, and feasible boundary lines for a parametric report."""
    plot_mode: str
    objective_mode: str
    x_label: str
    y_label: str
    x_boundary: float | None
    y_boundary: float | None
    x_boundary_label: str
    y_boundary_label: str
    single_condition_q_min_w: float | None = None
    front_is_coarse: bool = False


@dataclass(frozen=True)
class FailedCandidateItem:
    """Drawer summary for one failed candidate row with zero plot coordinates."""
    index: int
    failure_kind: str
    failure_label: str
    reason: str
    params_text: str
    detail_text: str


@dataclass(frozen=True)
class ParametricSelectedDetails:
    """Wrapped drawer sections rendered below SelectedDesignPanel for parametric reports."""
    governing_lines: tuple[tuple[str, str], ...]
    param_lines: tuple[tuple[str, str], ...]
    condition_summary: str
    condition_share: str
    condition_cells: tuple[ConditionCell, ...]
    flip_reasons: tuple[str, ...]
    accuracy_text: str


def is_parametric_report(report: Any) -> bool:
    """Return True when the object is an optimization_parametric_v1 report."""
    return isinstance(report, Mapping) and report.get("format") == PARAMETRIC_OPTIMIZATION_FORMAT


def failure_kind_label(kind: Any) -> str:
    """Return the Chinese display label for a backend failure kind key."""
    return FAILURE_KIND_LABELS_ZH[str(kind) if kind in FAILURE_KIND_LABELS_ZH else "other"]


def _recommended_set(report: Mapping[str, Any]) -> set[int]:
    if isinstance(rec := report.get("recommended_indices"), Sequence):
        return {int(i) for i in rec}
    if isinstance(ver := report.get("verified_pareto_indices"), Sequence) and str(report.get("recommendation_track") or "") in ("formal", "exploration"):
        return {int(i) for i in ver}
    return set()


def resolve_point_display_role(report: Mapping[str, Any], row: Mapping[str, Any]) -> str:
    """Resolve visual display role using backend recommended_indices and recommendation_track."""
    st = str(row.get("point_verification_status") or "pending_fine_check")
    if st in ("flipped", "fine_failed_physical", "fine_missing_or_corrupt", "pending_fine_check"):
        return st
    track, idx, rec_ids = str(report.get("recommendation_track") or "not_final_checked"), int(row.get("index", -1)), _recommended_set(report)
    if st == "passed_formal" and track == "formal" and idx in rec_ids:
        return "recommended_formal"
    if st == "passed_exploration" and track == "exploration" and idx in rec_ids:
        return "recommended_exploration"
    return "verified_not_recommended" if st in ("passed_formal", "passed_exploration") else "pending_fine_check"


def point_display_badge(report: Mapping[str, Any], row: Mapping[str, Any]) -> PointBadge:
    """Return badge label, tone, and weight combining verification status with recommendation track."""
    role = resolve_point_display_role(report, row)
    if role == "recommended_formal":
        return PointBadge(role, "正式推荐", "ok", 600, False)
    if role == "recommended_exploration":
        return PointBadge(role, "探索推荐", "warn", 800, True)
    if role == "verified_not_recommended":
        st, track = str(row.get("point_verification_status") or ""), str(report.get("recommendation_track") or "not_final_checked")
        lbl = ("已核（探索·待正式终验）" if st == "passed_exploration" else "已核（待终验）") if track in ("not_final_checked", "pending_fine_check") else "已核（未入选推荐）"
        return PointBadge(role, lbl, "sub", 500, False)
    if role == "pending_fine_check":
        return PointBadge(role, "待核", "sub", 500, False)
    return PointBadge(role, POINT_VERIFICATION_LABELS_ZH.get(role, "细网异常"), "err", 600, False)


def recommendation_track_badge(report: Mapping[str, Any]) -> PointBadge:
    """Return the study-level recommendation track badge from backend labels."""
    track = str(report.get("recommendation_track") or "not_final_checked")
    label = str(report.get("recommendation_label_zh") or RECOMMENDATION_LABELS_ZH.get(track, track))
    tone, weight, bold = {"exploration": ("warn", 800, True), "formal": ("ok", 600, False), "none": ("err", 600, False)}.get(track, ("sub", 500, False))
    return PointBadge(track, label, tone, weight, bold)


def read_accuracy_statement(report: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Read the per-side accuracy statement from the record or backend policy."""
    rec = report.get("per_side_accuracy_statement") if isinstance(report, Mapping) else None
    return rec if isinstance(rec, Mapping) and rec else PER_SIDE_ACCURACY_STATEMENT


def format_accuracy_summary(report: Mapping[str, Any] | None) -> str:
    """Build a Chinese summary string directly from backend accuracy notes."""
    stmt = read_accuracy_statement(report)
    parts = [str(sec.get("note_zh") or sec.get("note_en")).strip() for k in ("air_side", "water_side", "core_and_transfer_scope") if isinstance(sec := stmt.get(k), Mapping) and (sec.get("note_zh") or sec.get("note_en"))]
    return "\n".join(parts) if parts else "—"


def _opt_float(val: Any, *, positive: bool = False) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    num = float(val)
    return num if math.isfinite(num) and (not positive or num > 0.0) else None


def read_fine_check_tolerances(report: Mapping[str, Any] | None, *, design_index: int | None = None) -> tuple[float, float]:
    """Read (fine_metric_tol, fine_dp_metric_tol) from the record or backend defaults."""
    q_tol = dp_tol = None
    if isinstance(report, Mapping):
        sources: list[Any] = [report["fine_checks"].get(str(design_index))] if (design_index is not None and isinstance(report.get("fine_checks"), Mapping)) else []
        for src in (*sources, report.get("fine_check_config"), report.get("fine_check")):
            if isinstance(src, Mapping):
                q_tol = q_tol if q_tol is not None else _opt_float(src.get("fine_metric_tol"), positive=True)
                dp_tol = dp_tol if dp_tol is not None else _opt_float(src.get("fine_dp_metric_tol"), positive=True)
    return (q_tol if q_tol is not None else float(FINE_METRIC_TOL), dp_tol if dp_tol is not None else float(FINE_DP_METRIC_TOL))


def format_fine_check_tolerance_text(report: Mapping[str, Any] | None, *, design_index: int | None = None) -> str:
    """Format fine-check tolerances as Chinese percentage thresholds."""
    q_tol, dp_tol = read_fine_check_tolerances(report, design_index=design_index)
    return f"Q/出口温度 ≤ {q_tol * 100.0:g}% · 压降 ≤ {dp_tol * 100.0:g}%"


def usable_fraction_summary(report: Mapping[str, Any]) -> str:
    """Format usable count and fraction from a parametric report."""
    n_u, n_e = int(report.get("n_usable") or 0), int(report.get("n_evaluated") or 0)
    frac = _opt_float(report.get("usable_fraction"))
    pct = f"{100.0 * frac:.1f}%" if frac is not None else (f"{100.0 * n_u / n_e:.1f}%" if n_e > 0 else "—")
    return f"{n_u}/{n_e} ({pct})"


def _active_grid_snapshot(report: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[str, Mapping[str, Any], Mapping[str, Any]]:
    """Return (grid_kind, objectives, constraint_checks) strictly from the same grid."""
    idx, st, fine_obj = int(row.get("index", -1)), str(row.get("point_verification_status") or ""), row.get("fine_objectives")
    fc = (report.get("fine_checks") or {}).get(str(idx)) if isinstance(report.get("fine_checks"), Mapping) else None
    if st in ("passed_formal", "passed_exploration") and isinstance(fine_obj, Mapping):
        if isinstance(fc, Mapping) and isinstance(fc.get("fine_constraint_checks"), Mapping):
            return "fine", fine_obj, fc["fine_constraint_checks"]
        if not isinstance(fc, Mapping) and not (isinstance(row.get("constraint_checks"), Mapping) and row["constraint_checks"]):
            return "fine", fine_obj, {}
    return "coarse", row.get("objectives") or {}, row.get("constraint_checks") or {}


def parametric_axis_spec(report: Mapping[str, Any]) -> ParametricAxisSpec:
    """Resolve plot mode, axis labels, and feasible lines for a parametric report."""
    req = report.get("parametric_requirements") or {}
    mode = str(req.get("objective_mode") or report.get("objective_mode") or "pareto_q_dp")
    conds = report.get("conditions") or ()
    n_cond, has_q_min, agg = (len(conds) if conds else len(req.get("conditions") or ())), bool(req.get("has_q_min")), str(req.get("heat_aggregation") or "worst_ratio")
    front_is_coarse = not bool(set(report.get("verified_pareto_indices") or ()) & _recommended_set(report))
    if mode in ("min_mass", "min_volume"):
        is_m = mode == "min_mass"
        return ParametricAxisSpec("parametric_mass" if is_m else "parametric_volume", mode, "← 可行 (0%)     最大约束违反量 [%]", "← 更轻     芯体质量 m [kg]" if is_m else "← 更小     外包体积 V [L]", 0.0, None, "可行边界 0%", "", None, front_is_coarse)
    x_lbl = "← 压降更低     最紧压降限值占用比 R [1]"
    if n_cond <= 1 and has_q_min:
        q_min = _opt_float(next(iter((req.get("conditions") or {}).values()), {}).get("Q_min_W"), positive=True) if isinstance(req.get("conditions"), Mapping) else None
        return ParametricAxisSpec("parametric_pareto", mode, x_lbl, "换热量 Q [W]（达标比 Q/Q_min）", 1.0, q_min if q_min is not None else 1.0, "压降上限 R=1", "换热下限 Q_min" if q_min is not None else "达标线 U=1", q_min, front_is_coarse)
    if n_cond <= 1:
        return ParametricAxisSpec("parametric_pareto", mode, x_lbl, "换热量 Q [W]", 1.0, None, "压降上限 R=1", "", None, front_is_coarse)
    if has_q_min:
        return ParametricAxisSpec("parametric_pareto", mode, x_lbl, "最坏工况换热达标比 Q/Q_min [1]" if agg == "worst_ratio" else "多工况均值换热达标比 Q/Q_min [1]", 1.0, 1.0, "压降上限 R=1", "达标线 U=1", None, front_is_coarse)
    return ParametricAxisSpec("parametric_pareto", mode, x_lbl, "多工况平均换热量 Q [W]", 1.0, None, "压降上限 R=1", "", None, front_is_coarse)


def parametric_condition_header(report: Mapping[str, Any]) -> tuple[str, str]:
    """Return accurate Chinese condition-band objective summary and share text."""
    req = report.get("parametric_requirements") or {}
    mode = str(req.get("objective_mode") or report.get("objective_mode") or "pareto_q_dp")
    conds = report.get("conditions") or ()
    n_cond = len(conds) if conds else len(req.get("conditions") or ())
    if mode in ("min_mass", "min_volume"):
        return "逐项达标", "逐项约束"
    if n_cond <= 1:
        return "当前工况", ""
    if bool(req.get("has_q_min")):
        return ("最弱工况达标比", "按最弱工况取最小") if str(req.get("heat_aggregation") or "worst_ratio") == "worst_ratio" else (f"{n_cond} 工况均值达标比", f"各占 1/{n_cond}")
    return f"{n_cond} 工况平均换热量", f"各占 1/{n_cond}"


def _same_grid_signed_margin_pct(checks: Mapping[str, Any], obj: Mapping[str, Any]) -> float | None:
    vals = [v for e in checks.values() if isinstance(e, Mapping) and (v := _opt_float(e.get("max_residual"))) is not None]
    vals.extend(v for raw in (obj["analytic_residuals"].values() if isinstance(obj.get("analytic_residuals"), Mapping) else ()) if (v := _opt_float(raw)) is not None)
    return 100.0 * max(vals) if vals else None


def _point_xy(report: Mapping[str, Any], row: Mapping[str, Any], axis: ParametricAxisSpec) -> tuple[float, float, str]:
    grid_kind, obj, _ = _active_grid_snapshot(report, row)
    badge, g_lbl = point_display_badge(report, row), ("细网" if grid_kind == "fine" else "粗网")
    if axis.objective_mode in ("min_mass", "min_volume"):
        viol_pct, is_m = 100.0 * float(obj.get("max_violation") or 0.0), axis.objective_mode == "min_mass"
        y = float(obj.get("core_mass_kg", 0.0)) if is_m else 1000.0 * float(obj.get("envelope_volume_m3", 0.0))
        return viol_pct, y, f"{badge.label} ({g_lbl}) · {'质量' if is_m else '体积'} {val_unit(f'{y:.3f}', 'kg' if is_m else 'L')} · 违反量 {val_unit(f'{viol_pct:.2f}', '%')}"
    r_v, u_v = float(obj.get("R", 0.0)), float(obj.get("U", 0.0))
    if axis.single_condition_q_min_w is not None:
        q_w = u_v * axis.single_condition_q_min_w
        return r_v, q_w, f"{badge.label} ({g_lbl}) · Q {val_unit(f'{q_w:.0f}', 'W')} (Q/Q_min={u_v:.3f}) · R={r_v:.3f}"
    y_txt = val_unit(f"{u_v:.0f}", "W") if obj.get("heat_objective_unit") == "W" else f"{u_v:.3f}"
    return r_v, u_v, f"{badge.label} ({g_lbl}) · U={y_txt} · R={r_v:.3f}"


def _coarse_point_xy(row: Mapping[str, Any], axis: ParametricAxisSpec) -> tuple[float, float]:
    """Compute scatter coordinates strictly from coarse objectives (no fine-grid mixing)."""
    obj = row.get("objectives") or {}
    if axis.objective_mode in ("min_mass", "min_volume"):
        is_m = axis.objective_mode == "min_mass"
        return 100.0 * float(obj.get("max_violation") or 0.0), (
            float(obj.get("core_mass_kg", 0.0)) if is_m else 1000.0 * float(obj.get("envelope_volume_m3", 0.0))
        )
    r_v, u_v = float(obj.get("R", 0.0)), float(obj.get("U", 0.0))
    return r_v, (u_v * axis.single_condition_q_min_w if axis.single_condition_q_min_w is not None else u_v)


def parametric_front_xy(report: Mapping[str, Any], axis: ParametricAxisSpec) -> tuple[tuple[float, float], ...]:
    """Return same-grid front vertices: pure coarse data when front_is_coarse, else empty (use verified fine pts)."""
    if axis.plot_mode != "parametric_pareto" or not axis.front_is_coarse:
        return ()
    front_ids = set(report.get("coarse_pareto_indices") or report.get("pareto_indices") or ())
    coords: list[tuple[float, float]] = []
    for pos, row in enumerate(report.get("history") or ()):
        if not isinstance(row, Mapping) or row.get("status") != "completed" or not (row.get("objectives") or {}):
            continue
        idx, role = int(row.get("index", pos)), resolve_point_display_role(report, row)
        if idx in front_ids and role not in ("flipped", "fine_failed_physical", "fine_missing_or_corrupt"):
            coords.append(_coarse_point_xy(row, axis))
    coords.sort(key=lambda xy: (xy[0], -xy[1]))
    return tuple(coords)


def build_parametric_points(report: Mapping[str, Any]) -> tuple[list[ParetoPoint], list[int], ParametricAxisSpec]:
    """Build scatter points for completed parametric rows only (zero failed points)."""
    axis = parametric_axis_spec(report)
    ver_rec = set(report.get("verified_pareto_indices") or ()) & _recommended_set(report)
    front_ids = ver_rec or set(report.get("coarse_pareto_indices") or report.get("pareto_indices") or ())
    points, front_pos, pos_x = [], [], {}
    for pos, row in enumerate(report.get("history") or ()):
        _, obj, _ = _active_grid_snapshot(report, row) if isinstance(row, Mapping) else ("coarse", {}, {})
        if not isinstance(row, Mapping) or row.get("status") != "completed" or not obj:
            continue
        idx, (x, y, callout), role = int(row.get("index", pos)), _point_xy(report, row, axis), resolve_point_display_role(report, row)
        on_front = idx in front_ids and role not in ("flipped", "fine_failed_physical", "fine_missing_or_corrupt")
        points.append(ParetoPoint(idx, x, y, str(row.get("phase") or ""), on_front, False, bool(obj.get("feasible", row.get("feasible", False))), role, callout))
        pos_x[pos] = _coarse_point_xy(row, axis)[0] if axis.front_is_coarse else x
        if on_front:
            front_pos.append(pos)
    front_pos.sort(key=lambda p: pos_x.get(p, 0.0))
    return points, front_pos, axis


def _fmt_params(params: Mapping[str, Any] | None) -> str:
    if not isinstance(params, Mapping) or not params:
        return "—"
    parts = [f"{s}={num:.4g}{(' ' + u) if u else ''}" for k, (s, u) in _PARAM_SHORT.items() if k in params and (num := _opt_float(params[k])) is not None]
    return " · ".join(parts) if parts else "—"


def _param_lines(raw_params: Mapping[str, Any] | None, rounded_params: Mapping[str, Any] | None) -> tuple[tuple[str, str], ...]:
    raw_m, rnd_m, lines = (raw_params if isinstance(raw_params, Mapping) else {}), (rounded_params if isinstance(rounded_params, Mapping) else {}), []
    for k, (lbl, u) in _PARAM_SHORT.items():
        r_num, o_num = (_opt_float(rnd_m.get(k)) if k in rnd_m else None), (_opt_float(raw_m.get(k)) if k in raw_m else None)
        if r_num is None and o_num is None:
            continue
        unit = f" {u}" if u else ""
        val = f"{r_num:.4g}{unit}（原值 {o_num:.4g}{unit}）" if (r_num is not None and o_num is not None and not math.isclose(r_num, o_num, rel_tol=1e-9, abs_tol=1e-9)) else f"{(r_num if r_num is not None else o_num):.4g}{unit}"
        lines.append((lbl, val))
    return tuple(lines)


def failed_candidates(report: Mapping[str, Any]) -> list[FailedCandidateItem]:
    """Return drawer items for every failed parametric candidate row."""
    items: list[FailedCandidateItem] = []
    for pos, row in enumerate(report.get("history") or ()):
        if not isinstance(row, Mapping) or row.get("status") != "failed":
            continue
        idx, kind, reason = int(row.get("index", pos)), str(row.get("failure_kind") or "other"), str(row.get("reason") or "求解失败")
        label, batch = failure_kind_label(kind), row.get("batch")
        c_notes = [f"{c.get('condition_id')}: {c.get('reason')}" if c.get("condition_id") else str(c.get("reason")) for c in (batch.get("conditions") or () if isinstance(batch, Mapping) else ()) if isinstance(c, Mapping) and c.get("status") == "failed" and (c.get("condition_id") or c.get("reason"))]
        p_txt = _fmt_params(row.get("params"))
        items.append(FailedCandidateItem(idx, kind, label, c_notes[0] if c_notes else reason, p_txt, f"方案 #{idx} · {label}\n参数：{p_txt}\n原因：{'; '.join(c_notes) if c_notes else reason}"))
    return items


def format_failure_counts(report: Mapping[str, Any]) -> str:
    """Format non-zero failure counts using backend _FAILURE_KINDS keys."""
    counts = report.get("failure_counts")
    return " · ".join(f"{FAILURE_KIND_LABELS_ZH[k]} {int(counts[k])}" for k in _FAILURE_KINDS if int(counts.get(k) or 0) > 0) if isinstance(counts, Mapping) else ""


def parametric_plot_title_note(report: Mapping[str, Any]) -> str:
    """Build the top-right plot subtitle showing usable fraction and failure count."""
    n_fail, note = int(report.get("n_failed") or 0), f"可用率 {usable_fraction_summary(report)}"
    return f"{note} · {n_fail} 失败（右侧列表，图上不编造坐标）" if n_fail > 0 else note


def parametric_live_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Extract running KPI strings and Layer 1/2 diagnostics for parametric studies."""
    mode = str((report.get("parametric_requirements") or {}).get("objective_mode") or report.get("objective_mode") or "pareto_q_dp")
    done = [r for r in (report.get("history") or ()) if isinstance(r, Mapping) and r.get("status") == "completed"]
    feas = [r for r in done if r.get("feasible") is True]
    if mode == "min_mass":
        cap, val = "最优质量 [kg]", f"{min(float(r['objectives']['core_mass_kg']) for r in feas):.3f}" if feas else "暂无可行"
    elif mode == "min_volume":
        cap, val = "最小体积 [L]", f"{1000.0 * min(float(r['objectives']['envelope_volume_m3']) for r in feas):.3f}" if feas else "暂无可行"
    else:
        cap = "可行极值（不同方案）"
        val = (f"最低 R={min(float(r['objectives']['R']) for r in feas):.3f} · 最高 U=" + (f"{max(float(r['objectives']['U']) for r in feas):.0f} W" if feas[0]["objectives"].get("heat_objective_unit") == "W" else f"{max(float(r['objectives']['U']) for r in feas):.3f}")) if feas else "暂无可行"
    extra: list[str] = []
    if isinstance(ps := report.get("analytic_prescreen"), Mapping) and ps.get("total_tested"):
        extra.append(f"第 1 层 解析预筛排除率：{100.0 * float(ps.get('analytic_exclusion_ratio') or 0.0):.1f}% ({int(ps.get('total_excluded_analytic') or 0)}/{int(ps['total_tested'])})")
    if isinstance(fms := report.get("failure_model_summary"), Mapping):
        raw_m, act, fb = str(fms.get("model") or SOBOL_FAILURE_MODEL), int(fms.get("active_iterations") or 0), int(fms.get("fallback_iterations") or 0)
        extra.append(f"第 2 层 失败模型（{_FAILURE_MODEL_LABELS_ZH.get(raw_m, raw_m)}）：{'未激活' if act == 0 else f'已激活 {act} 轮' + (f'（可行优先 {fb} 轮）' if fb else '')}")
    if fail_txt := format_failure_counts(report):
        extra.append(f"失败分类：{fail_txt}")
    return {"best_caption": cap, "best_value": val, "usable_caption": "可用率", "usable_value": usable_fraction_summary(report), "extra_lines": extra}


def parametric_readout_spec(
    report: Mapping[str, Any], selected_pos: int | None, *, is_idle: bool, eta_text: str, action_notice: ReadoutNotice | None = None
) -> tuple[list[ReadoutItem], ReadoutNotice | None]:
    """Build bottom ReadoutStrip items and notice for a parametric report."""
    n_e, b, n_f, n_fail = report.get("n_evaluated"), report.get("design_budget"), report.get("n_feasible"), int(report.get("n_failed") or 0)
    track = recommendation_track_badge(report)
    items = [ReadoutItem("已评估", f"{n_e} / {b}" if isinstance(n_e, int) and isinstance(b, int) else "—"), ReadoutItem("可用率", usable_fraction_summary(report)), ReadoutItem("可行", str(n_f) if isinstance(n_f, int) else "—")]
    if not is_idle:
        items.extend((ReadoutItem("失败", str(n_fail), tone="warn" if n_fail else "fg"), ReadoutItem("剩余时间", eta_text)))
    else:
        items.append(ReadoutItem("推荐轨道", track.label, tone=track.tone))
        history = report.get("history") or ()
        if selected_pos is not None and 0 <= selected_pos < len(history) and (obj := _active_grid_snapshot(report, history[selected_pos])[1]):
            idx, mode = int(history[selected_pos].get("index", selected_pos)), str(obj.get("objective_mode") or report.get("objective_mode") or "pareto_q_dp")
            items.append(ReadoutItem(f"方案 #{idx} 质量", f"{float(obj['core_mass_kg']):.3f}", "kg") if mode == "min_mass" else (ReadoutItem(f"方案 #{idx} 体积", f"{1000.0 * float(obj['envelope_volume_m3']):.3f}", "L") if mode == "min_volume" else ReadoutItem(f"方案 #{idx} R", f"{float(obj['R']):.3f}")))
    notice = action_notice or {"cancelled": ReadoutNotice("已取消", "保留已完成样本", kind="warn"), "paused": ReadoutNotice("已暂停", "已保存检查点，可继续任务", kind="warn"), "failed": ReadoutNotice("运行中止", str(report.get("reason") or "详见状态记录"), kind="err")}.get(str(report.get("status") or ""))
    return items, notice


def _low_re_pair(mapping: Any) -> tuple[float | None, float | None]:
    if not isinstance(mapping, Mapping):
        return None, None
    return _opt_float(mapping.get("A")), _opt_float(mapping.get("B"))


def _extract_low_re(report: Mapping[str, Any], row: Mapping[str, Any], idx: int, *, grid_kind: str) -> tuple[float | None, float | None]:
    fc = (report.get("fine_checks") or {}).get(str(idx)) if isinstance(report.get("fine_checks"), Mapping) else None
    lr = fc.get("low_re_heat_share") if isinstance(fc, Mapping) and isinstance(fc.get("low_re_heat_share"), Mapping) else None
    if grid_kind == "fine":
        for src in (row.get("fine_low_re_heat_share_max"), lr.get("fine_max") if lr else None):
            a, b = _low_re_pair(src)
            if a is not None or b is not None:
                return a, b
        return None, None
    if lr is not None:
        for key in ("raw_coarse_max", "coarse_max"):
            a, b = _low_re_pair(lr.get(key))
            if a is not None or b is not None:
                return a, b
    ce = row.get("condition_eligibility")
    a_v = [v for e in (ce.values() if isinstance(ce, Mapping) else ()) if isinstance(e, Mapping) and isinstance(s := e.get("low_re_heat_share"), Mapping) and (v := _opt_float(s.get("A"))) is not None]
    b_v = [v for e in (ce.values() if isinstance(ce, Mapping) else ()) if isinstance(e, Mapping) and isinstance(s := e.get("low_re_heat_share"), Mapping) and (v := _opt_float(s.get("B"))) is not None]
    return (max(a_v) if a_v else None, max(b_v) if b_v else None)


def build_parametric_selected_data(
    report: Mapping[str, Any], history_pos: int, plot_indices: Sequence[int]
) -> tuple[SelectedDesignData, PointBadge, str, ParametricSelectedDetails]:
    """Build compact SelectedDesignData and wrapped parametric detail sections for one row."""
    history = report["history"]
    row = history[history_pos]
    idx, axis = int(row.get("index", history_pos)), parametric_axis_spec(report)
    grid_kind, obj, checks = _active_grid_snapshot(report, row)
    badge, tol_text = point_display_badge(report, row), format_fine_check_tolerance_text(report, design_index=idx)
    if axis.objective_mode in ("min_mass", "min_volume"):
        viol_pct, is_m = 100.0 * float(obj.get("max_violation") or 0.0), axis.objective_mode == "min_mass"
        val_txt = val_unit(f"{float(obj.get('core_mass_kg', 0.0)):.3f}", "kg") if is_m else val_unit(f"{1000.0 * float(obj.get('envelope_volume_m3', 0.0)):.3f}", "L")
        objectives = (ObjectiveCell("芯体质量" if is_m else "外包体积", val_txt), ObjectiveCell("最大约束违反量", val_unit(f"{viol_pct:.2f}", "%"), tone="ok" if viol_pct <= 0.0 else "warn"))
        front_title, front_sort = "前沿 / 可行方案", "质量 ↑" if is_m else "体积 ↑"
    else:
        u_v, r_v = float(obj.get("U", 0.0)), float(obj.get("R", 0.0))
        u_txt = val_unit(f"{u_v:.0f}", "W") if obj.get("heat_objective_unit") == "W" else f"{u_v:.3f}"
        objectives = (ObjectiveCell("换热目标 U", u_txt, tone="ok" if (obj.get("heat_objective_unit") != "W" and u_v >= 1.0) else "fg"), ObjectiveCell("最紧压降比 R", f"{r_v:.3f}", tone="ok" if r_v <= 1.0 else "warn"))
        front_title, front_sort = "粗网前沿方案" if axis.front_is_coarse else "已验证推荐前沿", "压降比 R ↑"

    lr_a, lr_b = _extract_low_re(report, row, idx, grid_kind=grid_kind)
    raw_st = POINT_VERIFICATION_LABELS_ZH.get(str(row.get("point_verification_status") or "pending_fine_check"), "待核")
    q_tol, dp_tol = read_fine_check_tolerances(report, design_index=idx)
    spec_rows = [
        SpecRow("当前网格", "细网复核" if grid_kind == "fine" else "粗网评估"),
        SpecRow("验证状态", badge.label if badge.label == raw_st else f"{badge.label} · {raw_st}", status_kind=badge.tone if badge.tone in ("ok", "warn", "err") else "idle", tone=badge.tone),
        SpecRow("细网容差", f"Q/T ≤ {q_tol * 100.0:g}% · ΔP ≤ {dp_tol * 100.0:g}%"),
        SpecRow("低 Re 占比", f"A {f'{100.0 * lr_a:.2f}%' if lr_a is not None else '—'} · B {f'{100.0 * lr_b:.2f}%' if lr_b is not None else '—'}"),
    ]
    if axis.objective_mode in ("min_mass", "min_volume") and (m_pct := _same_grid_signed_margin_pct(checks, obj)) is not None:
        spec_rows.append(SpecRow("同网有符号裕量", val_unit(signed(m_pct, "+.2f"), "%")))

    front_items = [
        FrontListItem(int(history[p].get("index", p)), pv, f"{pv:.3f}", hb.label, hb.tone if hb.tone in ("ok", "warn", "err") else "sub")
        for p in plot_indices
        for ho, hb in (((history[p].get("objectives") or {}) if axis.front_is_coarse else _active_grid_snapshot(report, history[p])[1], point_display_badge(report, history[p])),)
        for pv in (float(ho.get("core_mass_kg", 0.0)) if axis.objective_mode == "min_mass" else (1000.0 * float(ho.get("envelope_volume_m3", 0.0)) if axis.objective_mode == "min_volume" else float(ho.get("R", 0.0))),)
    ]
    cond_cells = []
    for c in report.get("conditions") or ():
        cid = str(c.get("condition_id") or "—")
        lines = [f"A {float(c['mass_flow_A_kg_s']):.4f} · B {float(c['mass_flow_B_kg_s']):.4f} kg/s"]
        if isinstance(ck := checks.get(cid) if isinstance(checks, Mapping) else None, Mapping):
            lines.append(f"Q {float(ck.get('Q_W', 0.0)):.0f} W · ΔP_A {float(ck.get('dP_A_Pa', 0.0)):.0f} Pa · ΔP_B {float(ck.get('dP_B_Pa', 0.0)):.0f} Pa")
        cond_cells.append(ConditionCell(cid, c.get("mass_flow_A_kg_s"), c.get("mass_flow_B_kg_s"), "\n".join(lines)))

    fc = (report.get("fine_checks") or {}).get(str(idx)) if isinstance(report.get("fine_checks"), Mapping) else None
    cond_sum, cond_share = parametric_condition_header(report)
    details = ParametricSelectedDetails(
        governing_lines=(("换热控制", str(obj.get("governing_heat_condition") or "—")), ("压降控制", f"{obj.get('governing_dp_condition') or '—'} / {obj.get('governing_dp_side') or '—'}")),
        param_lines=_param_lines(row.get("params"), row.get("rounded_params")),
        condition_summary=cond_sum, condition_share=cond_share, condition_cells=tuple(cond_cells),
        flip_reasons=tuple(str(r) for r in (fc.get("flip_reasons") or ())) if isinstance(fc, Mapping) else (),
        accuracy_text=format_accuracy_summary(report),
    )
    data = SelectedDesignData(
        index=idx, objectives=objectives, spec_rows=tuple(spec_rows), front_items=tuple(front_items),
        conditions=(), tag=badge.label, front_title=front_title, front_sort_label=front_sort,
        objective_mode="mass_requirements" if axis.objective_mode != "pareto_q_dp" else "mean",
        imported_conditions=True, can_load=False, can_export=False,
    )
    return data, badge, tol_text, details


def _stop_reason_zh(report: Mapping[str, Any]) -> str:
    key, k_stop = str(report.get("stop_reason") or ""), int(report.get("max_consecutive_failures") or DEFAULT_CONSECUTIVE_FAILURE_STOP)
    return {
        "consecutive_non_analytic_failures": f"连续 {k_stop} 次非解析失败 (K_fail_stop)",
        "insufficient_usable_initial_designs": "初始可用设计不足（贝叶斯优化至少需要 2 个不同可用初始点）",
        "candidate_pool_exhausted": "候选池耗尽（无剩余解析可行点）",
        "fatal_error": "遇到致命运行错误",
    }.get(key) or str(report.get("reason") or "未产生可用候选")


def all_failed_card_details(report: Mapping[str, Any]) -> dict[str, str]:
    """Return non-duplicated display fields for the centered card when n_usable == 0."""
    st, fail_txt, usable = str(report.get("status") or ""), format_failure_counts(report), usable_fraction_summary(report)
    if st in ("paused", "cancelled"):
        is_p = st == "paused"
        return {"title": "搜索已暂停（暂无可用设计）" if is_p else "搜索已取消（暂无可用设计）", "usable": usable, "stop_reason": "已保存检查点，可点击页首「继续已有任务…」恢复" if is_p else "用户已取消运行，尚未产生可用设计", "failure_breakdown": fail_txt or "无失败记录"}
    return {"title": "未获得可用设计", "usable": usable, "stop_reason": _stop_reason_zh(report), "failure_breakdown": fail_txt or "详见右侧失败候选列表"}


def can_run_single_fine_check(report: Mapping[str, Any] | None, row: Mapping[str, Any] | None) -> bool:
    """Return True when a completed parametric study row is eligible for on-demand fine check."""
    if not is_parametric_report(report) or report.get("status") != "completed":
        return False
    if not isinstance(row, Mapping) or row.get("status") != "completed":
        return False
    idx = row.get("index")
    if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
        return False
    if str(row.get("point_verification_status") or "pending_fine_check") != "pending_fine_check":
        return False
    fine_checks = report.get("fine_checks")
    return not (isinstance(fine_checks, Mapping) and str(idx) in fine_checks)


def has_completed_fine_grid(
    report: Mapping[str, Any] | None, row: Mapping[str, Any] | None, condition_id: str | None
) -> bool:
    """Return True when the selected parametric design has a completed fine-grid solve for condition_id."""
    if not is_parametric_report(report) or not isinstance(row, Mapping) or row.get("status") != "completed":
        return False
    if not isinstance(condition_id, str) or not condition_id.strip():
        return False
    idx = row.get("index")
    fc = (report.get("fine_checks") or {}).get(str(idx)) if isinstance(report.get("fine_checks"), Mapping) else None
    if not isinstance(fc, Mapping):
        return False
    rounding = fc.get("rounding")
    if isinstance(rounding, Mapping) and not rounding.get("analytic_feasible"):
        return False
    fine_batch = row.get("fine_batch")
    if isinstance(fine_batch, Mapping) and isinstance(fine_batch.get("conditions"), Sequence):
        return any(
            isinstance(c, Mapping) and c.get("condition_id") == condition_id and c.get("status") == "completed"
            for c in fine_batch["conditions"]
        )
    st = str(row.get("point_verification_status") or fc.get("point_verification_status") or "")
    fcc = fc.get("fine_constraint_checks")
    return st in ("passed_formal", "passed_exploration", "flipped") and isinstance(fcc, Mapping) and condition_id in fcc


def preset_from_loaded_parametric_design(window, cfg: Any) -> dict[str, Any]:
    """Map a validated 3D ComputeConfig into a CaseFiles partial preset."""
    if not getattr(cfg, "is_3d", False):
        raise ValueError("参数优化设计仅支持载入三维 (3D) 算例")
    snapshot = cfg.to_dict()
    fixed_cells = list(cfg.flags.fixed_port_x_cells) if cfg.flags.fixed_port_x_cells is not None else None
    combos = {
        "combo_dim": 1,
        "combo_zone_axis": 0,
        "combo_tpms": window.combo_tpms.findText(cfg.geometry.tpms),
        "combo_grid": 2 if fixed_cells is not None else window.combo_grid.findData(bool(cfg.flags.port_wall_refine)),
        "combo_df_mode": window.combo_df_mode.findData(cfg.df_mode),
        "combo_sco2_nu_mode": window.combo_sco2_nu_mode.findData(cfg.sco2_nu.mode),
    }
    if combos["combo_tpms"] < 0 or combos["combo_df_mode"] < 0 or combos["combo_sco2_nu_mode"] < 0 or combos["combo_grid"] < 0:
        raise ValueError("当前界面缺少与载入算例匹配的选项")
    for side in "AB":
        fl = getattr(cfg, f"fluid_{side}")
        cb_fl = getattr(window, f"combo_fluid{side}")
        labels = [cb_fl.itemText(i).lower().replace("₂", "2") for i in range(cb_fl.count())]
        if fl.type not in labels:
            raise ValueError(f"当前界面不支持流体 {side}：{fl.type}")
        combos[f"combo_fluid{side}"] = labels.index(fl.type)
        inlet_mode = "mass_flow" if fl.mass_flow_kg_s is not None else "velocity"
        combos[f"combo_inlet_mode{side}"] = getattr(window, f"combo_inlet_mode{side}").findData(inlet_mode)
        combos[f"combo_dir{side}"] = int(getattr(cfg, f"bc_{side}").dir)
    edits: dict[str, str] = {}
    for name, spec in LINE_EDITS.items():
        sec, key = spec.path.split(".")
        val = snapshot[sec][key]
        edits[name] = "" if val is None else (format(val, ".17g") if isinstance(val, float) else str(val))
    sco2_params = asdict(cfg.sco2_nu) if cfg.sco2_nu.mode == "experimental" else {}
    preset: dict[str, Any] = {
        "line_edits": edits,
        "combos": combos,
        "checks": {"chk_zones": False, "chk_allow_extrap": bool(cfg.extrap.allow)},
        "zone_inputs": {
            "rows": [], "grid_nx": 2, "pareto_x_decision": None,
            "pareto_y_trans_inlet": float(cfg.zones.pareto_y_trans_inlet),
            "pareto_y_trans_outlet": float(cfg.zones.pareto_y_trans_outlet),
        },
        "continuous_field": None,
        "sco2_nu_parameters": sco2_params,
        "temp_unit": "K",
    }
    if fixed_cells is not None:
        preset["fixed_port_x_cells"] = fixed_cells
    return preset


@dataclass(frozen=True)
class QuickToBoSeed:
    """Validated Quick Design handoff payload for parametric 3D BO (initial values only)."""
    conditions: tuple[dict[str, Any], ...]
    solid_density_kg_m3: float
    arrangement: str
    active_variables: tuple[str, ...]
    bounds: dict[str, tuple[float, float]]
    initial_candidate: dict[str, float]
    dp_display_lines: tuple[str, ...]
    banner_text: str


def build_quick_to_bo_seed(
    design: Any,
    cases: Sequence[Any],
    params: Mapping[str, Any],
    *,
    case_fluid_a: str,
    case_fluid_b: str,
) -> QuickToBoSeed:
    """Validate and map a Quick Design candidate into manual parametric BO rows and initial seed."""
    case_list = list(cases or ())
    if not (1 <= len(case_list) <= 4):
        raise ValueError(f"参数优化支持 1 至 4 个工况，当前快速设计包含 {len(case_list)} 个工况")
    # W2: require exact fluid-type match before hot->A, cold->B mapping.
    for c in case_list:
        hf, cf = str(getattr(c, "hot_fluid", "")).strip().lower(), str(getattr(c, "cold_fluid", "")).strip().lower()
        if hf != case_fluid_a or cf != case_fluid_b:
            raise ValueError(
                f"快速设计工况 {getattr(c, 'case', '—')} 的流体（热侧 {hf} / 冷侧 {cf}）与当前算例页流体"
                f"（A 侧 {case_fluid_a} / B 侧 {case_fluid_b}）不一致，请先在算例页切换对应流体后再转入。"
            )
    rho_s = _opt_float(params.get("rho_s"), positive=True)
    if rho_s is None:
        raise ValueError("快速设计实体密度无效，无法转入参数优化")
    arr = str(params.get("arrangement") or getattr(design, "arrangement", "cross") or "cross")
    if arr not in ("cross", "counter"):
        raise ValueError(f"不支持的流动布置：{arr}")
    l_val, t_val = _opt_float(getattr(design, "l", None), positive=True), _opt_float(getattr(design, "t", None), positive=True)
    if l_val is None or t_val is None:
        raise ValueError("快速设计胞元参数无效，无法转入参数优化")
    dom = load_preparation_df_parameters()["domain"]
    l_lo, l_hi = float(dom["L_nodes_mm"][0]), float(dom["L_nodes_mm"][-1])
    t_lo, t_hi = float(dom["t_nodes_mm"][0]), float(dom["t_nodes_mm"][-1])
    if not (l_lo <= l_val <= l_hi) or not (t_lo <= t_val <= t_hi):
        raise ValueError(
            f"快速设计胞元尺寸 ({l_val:g} / {t_val:g} mm) 超出后端标定域 "
            f"L ∈ [{l_lo:g}, {l_hi:g}] mm, t ∈ [{t_lo:g}, {t_hi:g}] mm"
        )
    # W1: validate condition rows strictly through backend validators.
    backend_rows: list[dict[str, Any]] = []
    gui_rows: list[dict[str, Any]] = []
    dp_lines: list[str] = []
    duty_kinds: list[str] = []
    for c in case_list:
        cid = f"C{c.case}"
        b_row = {
            "condition_id": cid,
            "T_in_A_K": float(c.T_in_h), "P_in_A_Pa": float(c.P_in_h), "mass_flow_A_kg_s": float(c.mdot_h),
            "T_in_B_K": float(c.T_in_c), "P_in_B_Pa": float(c.P_in_c), "mass_flow_B_kg_s": float(c.mdot_c),
        }
        backend_rows.append(b_row)
        # C5 + X1: convert positive dPlim fraction using same-side inlet pressure of same Quick case; leave blank if non-positive.
        dp_a_f, dp_b_f = _opt_float(getattr(c, "dPlim_h", None), positive=True), _opt_float(getattr(c, "dPlim_c", None), positive=True)
        dp_a_pa = dp_a_f * float(c.P_in_h) if dp_a_f is not None else None
        dp_b_pa = dp_b_f * float(c.P_in_c) if dp_b_f is not None else None
        a_txt = f"{dp_a_f * 100.0:g}% → {dp_a_pa:.6g} Pa" if dp_a_pa is not None else "未设定（请手填）"
        b_txt = f"{dp_b_f * 100.0:g}% → {dp_b_pa:.6g} Pa" if dp_b_pa is not None else "未设定（请手填）"
        dp_lines.append(f"{cid}：A(热) {a_txt} · B(冷) {b_txt}")
        if getattr(c, "dT", None) is not None and "热侧温降 dT_h" not in duty_kinds:
            duty_kinds.append("热侧温降 dT_h")
        if getattr(c, "Q", None) is not None and "热侧放热量 Q" not in duty_kinds:
            duty_kinds.append("热侧放热量 Q")
        gui_rows.append({
            "condition_id": cid,
            "T_in_A_K": format(float(c.T_in_h), ".17g"), "P_in_A_Pa": format(float(c.P_in_h), ".17g"),
            "mass_flow_A_kg_s": format(float(c.mdot_h), ".17g"),
            "T_in_B_K": format(float(c.T_in_c), ".17g"), "P_in_B_Pa": format(float(c.P_in_c), ".17g"),
            "mass_flow_B_kg_s": format(float(c.mdot_c), ".17g"),
            "dP_A_max_Pa": "" if dp_a_pa is None else format(dp_a_pa, ".17g"),
            "dP_B_max_Pa": "" if dp_b_pa is None else format(dp_b_pa, ".17g"),
            "Q_min_W": "",
        })
    study.validate_condition_table({"conditions": backend_rows})
    study.validate_condition_air_pressures(backend_rows, case_fluid_a, case_fluid_b, error_text=air_pressure_limit_error_zh)

    def _window_bounds(val: float, half: float, lo_lim: float, hi_lim: float) -> tuple[float, float]:
        lo = max(lo_lim, round(val - half, 4))
        hi = min(hi_lim, round(val + half, 4))
        if hi <= lo:
            lo, hi = lo_lim, hi_lim
        return lo, hi

    bounds = {
        "L_cell_mm": _window_bounds(l_val, 1.0, l_lo, l_hi),
        "t_wall_mm": _window_bounds(t_val, 0.1, t_lo, t_hi),
    }
    lx = _opt_float(getattr(design, "Lx", None), positive=True)
    s_v = _opt_float(getattr(design, "s", None), positive=True)
    h_v = _opt_float(getattr(design, "height", None), positive=True) or s_v
    env_txt = f"快速设计外包参考 {lx * 1e3:.0f}×{s_v * 1e3:.0f}×{h_v * 1e3:.0f} mm（未改动算例页外包）" if (lx and s_v and h_v) else ""
    duty_src = " / ".join(duty_kinds) if duty_kinds else "dT / 热侧 Q"
    banner_parts = [
        f"来自快速设计初值：L={l_val:g} mm, t={t_val:g} mm · 范围 L [{bounds['L_cell_mm'][0]:g}, {bounds['L_cell_mm'][1]:g}] mm, t [{bounds['t_wall_mm'][0]:g}, {bounds['t_wall_mm'][1]:g}] mm",
        f"压降上限按同侧入口绝压换算：{'；'.join(dp_lines)}",
        f"提示：未将快速设计的{duty_src}转为冷侧 Q_min_W（已留空，可按需手填）。" + (f" {env_txt}" if env_txt else ""),
    ]
    return QuickToBoSeed(
        conditions=tuple(gui_rows),
        solid_density_kg_m3=rho_s,
        arrangement=arr,
        active_variables=("L_cell_mm", "t_wall_mm"),
        bounds=bounds,
        initial_candidate={"L_cell_mm": l_val, "t_wall_mm": t_val},
        dp_display_lines=tuple(dp_lines),
        banner_text="\n".join(banner_parts),
    )
