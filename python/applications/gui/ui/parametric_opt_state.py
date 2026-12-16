"""View-model adapter for parametric 3D Bayesian optimization records."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from tm1.applications.optimization.parametric_fine_check import (
    PARAMETRIC_OPTIMIZATION_FORMAT, POINT_VERIFICATION_STATUSES, RECOMMENDATION_LABELS_ZH,
)
from tm1.applications.optimization.parametric_optimizer import _FAILURE_KINDS
from tm1.postprocess.verification_policy import FINE_DP_METRIC_TOL, FINE_METRIC_TOL, PER_SIDE_ACCURACY_STATEMENT

from .design_peek import ConditionCell, FrontListItem, ObjectiveCell, SelectedDesignData, SpecRow
from .pareto_view import ParetoPoint
from .readout_strip import ReadoutItem, ReadoutNotice
from .symbols import signed, val_unit

FAILURE_KIND_LABELS_ZH: dict[str, str] = {
    "choked_flow": "窒息", "water_state": "水相异常", "not_converged": "未收敛",
    "applicability": "适用域拒入", "preparation": "前处理失败", "other": "其他",
}
assert set(FAILURE_KIND_LABELS_ZH) == set(_FAILURE_KINDS)

POINT_STATUS_META: dict[str, tuple[str, str, int]] = {
    "passed_formal": ("正式推荐", "ok", 600), "passed_exploration": ("探索推荐", "warn", 800),
    "pending_fine_check": ("待核", "sub", 500), "flipped": ("细网翻转", "err", 600),
    "fine_failed_physical": ("细网求解失败", "err", 600), "fine_missing_or_corrupt": ("细网证据异常", "err", 600),
}
assert set(POINT_STATUS_META) == set(POINT_VERIFICATION_STATUSES)

_STOP_REASON_LABELS_ZH = {
    "consecutive_non_analytic_failures": "连续 5 次非解析失败 (K_fail_stop)",
    "insufficient_initial_usable": "初始可用点不足 (< 2)",
    "candidate_pool_exhausted": "候选池耗尽（无剩余解析可行点）",
    "fatal_error": "遇到致命运行错误",
}
_PARAM_SHORT = {
    "L_dom_m": ("L", "m"), "H_dom_m": ("H", "m"), "Lz_m": ("Lz", "m"),
    "L_cell_mm": ("L_cell", "mm"), "t_wall_mm": ("t_wall", "mm"),
    "w_frac": ("w_frac", ""), "in_ctr_frac": ("in_ctr", ""), "out_ctr_frac": ("out_ctr", ""),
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


@dataclass(frozen=True)
class FailedCandidateItem:
    """Drawer summary for one failed candidate row with zero plot coordinates."""

    index: int
    failure_kind: str
    failure_label: str
    reason: str
    params_text: str
    detail_text: str


def is_parametric_report(report: Any) -> bool:
    """Return True when the object is an optimization_parametric_v1 report."""
    return isinstance(report, Mapping) and report.get("format") == PARAMETRIC_OPTIMIZATION_FORMAT


def failure_kind_label(kind: Any) -> str:
    """Return the Chinese display label for a backend failure kind key."""
    return FAILURE_KIND_LABELS_ZH[str(kind) if kind in FAILURE_KIND_LABELS_ZH else "other"]


def point_status_badge(status: str | None) -> PointBadge:
    """Return label, tone, and font weight for a point verification status."""
    key = str(status) if status in POINT_STATUS_META else "pending_fine_check"
    label, tone, weight = POINT_STATUS_META[key]
    return PointBadge(key, label, tone, weight, weight >= 700)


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
        sources.extend((report.get("fine_check_config"), report.get("fine_check")))
        for src in sources:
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


def parametric_axis_spec(report: Mapping[str, Any]) -> ParametricAxisSpec:
    """Resolve plot mode, axis labels, and feasible lines for a parametric report."""
    req = report.get("parametric_requirements") or {}
    mode = str(req.get("objective_mode") or report.get("objective_mode") or "pareto_q_dp")
    conds = report.get("conditions") or ()
    n_cond = len(conds) if conds else len(req.get("conditions") or ())
    has_q_min, agg = bool(req.get("has_q_min")), str(req.get("heat_aggregation") or "worst_ratio")
    if mode in ("min_mass", "min_volume"):
        is_m = mode == "min_mass"
        return ParametricAxisSpec("parametric_mass" if is_m else "parametric_volume", mode, "← 可行     最大约束残差 [%]", "← 更轻     芯体质量 m [kg]" if is_m else "← 更小     外包体积 V [L]", 0.0, None, "可行边界 0%", "")
    x_lbl = "← 压降更低     最紧压降限值占用比 R [1]"
    if n_cond <= 1 and has_q_min:
        req_c = req.get("conditions") or {}
        q_min = _opt_float(next(iter(req_c.values()), {}).get("Q_min_W"), positive=True) if isinstance(req_c, Mapping) else None
        return ParametricAxisSpec("parametric_pareto", mode, x_lbl, "换热量 Q [W]（达标比 Q/Q_min）", 1.0, q_min if q_min is not None else 1.0, "压降上限 R=1", "换热下限 Q_min" if q_min is not None else "达标线 U=1", q_min)
    if n_cond <= 1:
        return ParametricAxisSpec("parametric_pareto", mode, x_lbl, "换热量 Q [W]", 1.0, None, "压降上限 R=1", "")
    if has_q_min:
        return ParametricAxisSpec("parametric_pareto", mode, x_lbl, "最坏工况换热达标比 Q/Q_min [1]" if agg == "worst_ratio" else "多工况均值换热达标比 Q/Q_min [1]", 1.0, 1.0, "压降上限 R=1", "达标线 U=1")
    return ParametricAxisSpec("parametric_pareto", mode, x_lbl, "多工况平均换热量 Q [W]", 1.0, None, "压降上限 R=1", "")


def _active_objectives(row: Mapping[str, Any]) -> Mapping[str, Any]:
    fine_obj = row.get("fine_objectives")
    if row.get("point_verification_status") in ("passed_formal", "passed_exploration") and isinstance(fine_obj, Mapping):
        return fine_obj
    return row.get("objectives") or {}


def _signed_max_residual_pct(row: Mapping[str, Any], obj: Mapping[str, Any]) -> float:
    vals = [v for e in (row["constraint_checks"].values() if isinstance(row.get("constraint_checks"), Mapping) else ()) if isinstance(e, Mapping) and (v := _opt_float(e.get("max_residual"))) is not None]
    vals.extend(v for raw in (obj["analytic_residuals"].values() if isinstance(obj.get("analytic_residuals"), Mapping) else ()) if (v := _opt_float(raw)) is not None)
    return 100.0 * (max(vals) if vals else float(obj.get("max_violation") or 0.0))


def _point_xy(row: Mapping[str, Any], axis: ParametricAxisSpec) -> tuple[float, float, str]:
    obj, badge = _active_objectives(row), point_status_badge(row.get("point_verification_status"))
    if axis.objective_mode in ("min_mass", "min_volume"):
        x, is_m = _signed_max_residual_pct(row, obj), axis.objective_mode == "min_mass"
        y = float(obj.get("core_mass_kg", 0.0)) if is_m else 1000.0 * float(obj.get("envelope_volume_m3", 0.0))
        return x, y, f"{badge.label} · {'质量' if is_m else '体积'} {val_unit(f'{y:.3f}', 'kg' if is_m else 'L')} · 残差 {val_unit(signed(x, '+.2f'), '%')}"
    r_v, u_v = float(obj.get("R", 0.0)), float(obj.get("U", 0.0))
    if axis.single_condition_q_min_w is not None:
        q_w = u_v * axis.single_condition_q_min_w
        return r_v, q_w, f"{badge.label} · Q {val_unit(f'{q_w:.0f}', 'W')} (Q/Q_min={u_v:.3f}) · R={r_v:.3f}"
    y_txt = val_unit(f"{u_v:.0f}", "W") if obj.get("heat_objective_unit") == "W" else f"{u_v:.3f}"
    return r_v, u_v, f"{badge.label} · U={y_txt} · R={r_v:.3f}"


def build_parametric_points(report: Mapping[str, Any]) -> tuple[list[ParetoPoint], list[int], ParametricAxisSpec]:
    """Build scatter points for completed parametric rows only (zero failed points)."""
    axis = parametric_axis_spec(report)
    verified = set(report.get("verified_pareto_indices") or ())
    front_ids = verified or set(report.get("pareto_indices") or report.get("coarse_pareto_indices") or ())
    points, front_pos, pos_x = [], [], {}
    for pos, row in enumerate(report.get("history") or ()):
        if not isinstance(row, Mapping) or row.get("status") != "completed" or not _active_objectives(row):
            continue
        idx = int(row.get("index", pos))
        x, y, callout = _point_xy(row, axis)
        st = str(row.get("point_verification_status") or "pending_fine_check")
        on_front = (idx in front_ids or pos in front_ids) and st not in ("flipped", "fine_failed_physical")
        points.append(ParetoPoint(idx, x, y, str(row.get("phase") or ""), on_front, False, bool(row.get("feasible", False)), st, callout))
        pos_x[pos] = x
        if on_front:
            front_pos.append(pos)
    front_pos.sort(key=lambda p: pos_x.get(p, 0.0))
    return points, front_pos, axis


def _fmt_params(params: Mapping[str, Any] | None) -> str:
    if not isinstance(params, Mapping) or not params:
        return "—"
    parts = [f"{s}={num:.4g}{(' ' + u) if u else ''}" for k, (s, u) in _PARAM_SHORT.items() if k in params and (num := _opt_float(params[k])) is not None]
    return " · ".join(parts) if parts else "—"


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
        items.append(FailedCandidateItem(idx, kind, label, c_notes[0] if c_notes else reason, p_txt, f"方案 #{idx} · {label} ({kind})\n参数：{p_txt}\n原因：{'; '.join(c_notes) if c_notes else reason}"))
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
        pool, cap = feas or done, "最优目标 (R · U)"
        if pool:
            br = min(float(r["objectives"]["R"]) for r in pool)
            bu = max(float(r["objectives"]["U"]) for r in pool)
            u_s = f"{bu:.0f} W" if pool[0]["objectives"].get("heat_objective_unit") == "W" else f"{bu:.3f}"
            val = f"R={br:.3f} · U={u_s}"
        else:
            val = "—"
    extra: list[str] = []
    if isinstance(ps := report.get("analytic_prescreen"), Mapping) and ps.get("total_tested"):
        extra.append(f"Layer 1 预筛排除率：{100.0 * float(ps.get('analytic_exclusion_ratio') or 0.0):.1f}% ({int(ps.get('total_excluded_analytic') or 0)}/{int(ps['total_tested'])})")
    if isinstance(fms := report.get("failure_model_summary"), Mapping):
        act, fb = int(fms.get("active_iterations") or 0), int(fms.get("fallback_iterations") or 0)
        extra.append(f"Layer 2 失败模型 ({fms.get('model') or 'none'})：{'未激活' if act == 0 else f'已激活 {act} 轮' + (f'（可行优先 {fb} 轮）' if fb else '')}")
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
        if selected_pos is not None and 0 <= selected_pos < len(history) and (obj := _active_objectives(history[selected_pos])):
            idx, mode = int(history[selected_pos].get("index", selected_pos)), str(obj.get("objective_mode") or report.get("objective_mode") or "pareto_q_dp")
            items.append(ReadoutItem(f"方案 #{idx} 质量", f"{float(obj['core_mass_kg']):.3f}", "kg") if mode == "min_mass" else (ReadoutItem(f"方案 #{idx} 体积", f"{1000.0 * float(obj['envelope_volume_m3']):.3f}", "L") if mode == "min_volume" else ReadoutItem(f"方案 #{idx} R", f"{float(obj['R']):.3f}")))
    notice = action_notice or {"cancelled": ReadoutNotice("已取消", "保留已完成样本", kind="warn"), "paused": ReadoutNotice("已暂停", "已保存检查点，可继续任务", kind="warn"), "failed": ReadoutNotice("运行中止", str(report.get("reason") or "详见状态记录"), kind="err")}.get(str(report.get("status") or ""))
    return items, notice


def _extract_low_re(report: Mapping[str, Any], row: Mapping[str, Any], idx: int) -> tuple[float | None, float | None]:
    if isinstance(flr := row.get("fine_low_re_heat_share_max"), Mapping):
        return _opt_float(flr.get("A")), _opt_float(flr.get("B"))
    fc = (report.get("fine_checks") or {}).get(str(idx)) if isinstance(report.get("fine_checks"), Mapping) else None
    if isinstance(fc, Mapping) and isinstance(lr := fc.get("low_re_heat_share"), Mapping) and isinstance(fm := lr.get("fine_max") or lr.get("coarse_max"), Mapping):
        return _opt_float(fm.get("A")), _opt_float(fm.get("B"))
    ce = row.get("condition_eligibility")
    a_v = [v for e in (ce.values() if isinstance(ce, Mapping) else ()) if isinstance(e, Mapping) and isinstance(s := e.get("low_re_heat_share"), Mapping) and (v := _opt_float(s.get("A"))) is not None]
    b_v = [v for e in (ce.values() if isinstance(ce, Mapping) else ()) if isinstance(e, Mapping) and isinstance(s := e.get("low_re_heat_share"), Mapping) and (v := _opt_float(s.get("B"))) is not None]
    return (max(a_v) if a_v else None, max(b_v) if b_v else None)


def build_parametric_selected_data(report: Mapping[str, Any], history_pos: int, plot_indices: Sequence[int]) -> tuple[SelectedDesignData, PointBadge, str]:
    """Build SelectedDesignData, PointBadge, and tolerance text for one completed row."""
    history = report["history"]
    row = history[history_pos]
    idx, axis, obj = int(row.get("index", history_pos)), parametric_axis_spec(report), _active_objectives(row)
    badge, tol_text = point_status_badge(row.get("point_verification_status")), format_fine_check_tolerance_text(report, design_index=idx)
    if axis.objective_mode in ("min_mass", "min_volume"):
        res_pct, is_m = _signed_max_residual_pct(row, obj), axis.objective_mode == "min_mass"
        val_txt = val_unit(f"{float(obj.get('core_mass_kg', 0.0)):.3f}", "kg") if is_m else val_unit(f"{1000.0 * float(obj.get('envelope_volume_m3', 0.0)):.3f}", "L")
        objectives = (ObjectiveCell("芯体质量" if is_m else "外包体积", val_txt), ObjectiveCell("最大约束残差", val_unit(signed(res_pct, "+.2f"), "%"), tone="ok" if res_pct <= 0 else "warn"))
        front_title, front_sort = "前沿 / 可行方案", "质量 ↑" if is_m else "体积 ↑"
    else:
        u_v, r_v = float(obj.get("U", 0.0)), float(obj.get("R", 0.0))
        u_txt = val_unit(f"{u_v:.0f}", "W") if obj.get("heat_objective_unit") == "W" else f"{u_v:.3f}"
        objectives = (ObjectiveCell("换热目标 U", u_txt, tone="ok" if (obj.get("heat_objective_unit") != "W" and u_v >= 1.0) else "fg"), ObjectiveCell("最紧压降比 R", f"{r_v:.3f}", tone="ok" if r_v <= 1.0 else "warn"))
        front_title, front_sort = "前沿方案", "压降比 R ↑"

    raw_p, rnd_p = _fmt_params(row.get("params")), row.get("rounded_params")
    lr_a, lr_b = _extract_low_re(report, row, idx)
    spec_rows = [
        SpecRow("验证状态", badge.label, status_kind=badge.tone if badge.tone in ("ok", "warn", "err") else "idle", tone=badge.tone),
        SpecRow("细网容差", tol_text),
        SpecRow("设计参数", f"{_fmt_params(rnd_p)}（原值：{raw_p}）" if isinstance(rnd_p, Mapping) and rnd_p else raw_p),
        SpecRow("控制工况 / 侧", f"换热 {obj.get('governing_heat_condition') or '—'} · 压降 {obj.get('governing_dp_condition') or '—'}/{obj.get('governing_dp_side') or '—'}"),
        SpecRow("双侧低 Re 占比", f"A {f'{100.0 * lr_a:.2f}%' if lr_a is not None else '—'} · B {f'{100.0 * lr_b:.2f}%' if lr_b is not None else '—'}"),
    ]
    fc = (report.get("fine_checks") or {}).get(str(idx)) if isinstance(report.get("fine_checks"), Mapping) else None
    if isinstance(fc, Mapping) and fc.get("flip_reasons"):
        spec_rows.append(SpecRow("细网翻转原因", "；".join(str(r) for r in fc["flip_reasons"]), status_kind="err", tone="err"))
    spec_rows.append(SpecRow("精度说明", format_accuracy_summary(report), status_kind="idle"))

    front_items = [
        FrontListItem(int(history[p].get("index", p)), pv, f"{pv:.3f}", hb.label, hb.tone if hb.tone in ("ok", "warn", "err") else "sub")
        for p in plot_indices
        for ho, hb in ((_active_objectives(history[p]), point_status_badge(history[p].get("point_verification_status"))),)
        for pv in (float(ho.get("core_mass_kg", 0.0)) if axis.objective_mode == "min_mass" else (1000.0 * float(ho.get("envelope_volume_m3", 0.0)) if axis.objective_mode == "min_volume" else float(ho.get("R", 0.0))),)
    ]
    checks = row.get("constraint_checks") or {}
    cond_cells = []
    for c in report.get("conditions") or ():
        cid = str(c.get("condition_id") or "—")
        lines = [f"A {float(c['mass_flow_A_kg_s']):.4f} · B {float(c['mass_flow_B_kg_s']):.4f}"]
        if isinstance(ck := checks.get(cid) if isinstance(checks, Mapping) else None, Mapping):
            lines.append(f"Q {float(ck.get('Q_W', 0.0)):.0f} W · dP_A {float(ck.get('dP_A_Pa', 0.0)):.0f} Pa · dP_B {float(ck.get('dP_B_Pa', 0.0)):.0f} Pa")
        cond_cells.append(ConditionCell(cid, c.get("mass_flow_A_kg_s"), c.get("mass_flow_B_kg_s"), "\n".join(lines)))
    data = SelectedDesignData(
        index=idx, objectives=objectives, spec_rows=tuple(spec_rows), front_items=tuple(front_items),
        conditions=tuple(cond_cells), tag=badge.label, front_title=front_title, front_sort_label=front_sort,
        objective_mode="mass_requirements" if axis.objective_mode != "pareto_q_dp" else "mean",
        imported_conditions=True, can_load=False, can_export=False,
    )
    return data, badge, tol_text


def all_failed_card_details(report: Mapping[str, Any]) -> dict[str, str]:
    """Return display fields for the centered f09 card when n_usable == 0."""
    stop_txt = _STOP_REASON_LABELS_ZH.get(str(report.get("stop_reason") or "")) or str(report.get("reason") or "未产生可用候选")
    fail_txt = format_failure_counts(report)
    return {"title": "未获得可用设计", "condition": f"可用率 {usable_fraction_summary(report)}", "stage": stop_txt, "reason": f"{stop_txt}（{fail_txt}）" if fail_txt else stop_txt}
