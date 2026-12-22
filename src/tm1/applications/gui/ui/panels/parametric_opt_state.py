from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any

from tm1.applications.optimization import optimization_job as study
from tm1.applications.optimization.parametric_fine_check import DEFAULT_CONSECUTIVE_FAILURE_STOP, PARAMETRIC_OPTIMIZATION_FORMAT, POINT_VERIFICATION_STATUSES, RECOMMENDATION_LABELS_ZH
from tm1.applications.optimization.parametric_optimizer import DEFAULT_BO_FAILURE_MODEL, SOBOL_FAILURE_MODEL, _FAILURE_KINDS
from tm1.model_configs.model_parameters import air_pressure_limit_error_zh, load_preparation_df_parameters
from tm1.postprocess.verification_policy import FINE_DP_METRIC_TOL, FINE_METRIC_TOL, PER_SIDE_ACCURACY_STATEMENT

from tm1.applications.gui.ui.widgets.design_peek import ConditionCell, FrontListItem, ObjectiveCell, SelectedDesignData, SpecRow
from tm1.applications.gui.ui.plotting.pareto_view import ParetoPoint
from tm1.applications.gui.ui.widgets.readout_strip import ReadoutItem, ReadoutNotice
from tm1.applications.gui.ui.theme.symbols import signed, val_unit
from tm1.applications.gui.ui.shell.window_config import LINE_EDITS

FAILURE_KIND_LABELS_ZH: dict[str, str] = {"choked_flow": "窒息", "water_state": "水相异常", "not_converged": "未收敛", "applicability": "适用域拒入", "preparation": "前处理失败", "other": "其他"}
POINT_VERIFICATION_LABELS_ZH: dict[str, str] = {"passed_formal": "细网通过（正式）", "passed_exploration": "细网通过（探索）", "pending_fine_check": "待核", "flipped": "细网翻转", "fine_failed_physical": "细网求解失败", "fine_missing_or_corrupt": "细网证据异常"}
assert set(FAILURE_KIND_LABELS_ZH) == set(_FAILURE_KINDS) and set(POINT_VERIFICATION_LABELS_ZH) == set(POINT_VERIFICATION_STATUSES)

_FAILURE_MODEL_LABELS_ZH = {DEFAULT_BO_FAILURE_MODEL: "高斯过程失败模型", SOBOL_FAILURE_MODEL: "未启用"}
_BAD_ROLES = ("flipped", "fine_failed_physical", "fine_missing_or_corrupt")
_PARAM_SHORT = {"L_dom_m": ("长度 L", "m"), "H_dom_m": ("高度 H", "m"), "Lz_m": ("深度 Lz", "m"), "L_cell_mm": ("胞元 L", "mm"), "t_wall_mm": ("壁厚 t", "mm"), "w_frac": ("端口宽比", ""), "in_ctr_frac": ("入口中心", ""), "out_ctr_frac": ("出口中心", "")}

@dataclass(frozen=True, slots=True)
class PointBadge:
    status: str; label: str; tone: str; weight: int; bold: bool

@dataclass(frozen=True, slots=True)
class ParametricAxisSpec:
    plot_mode: str; objective_mode: str; x_label: str; y_label: str; x_boundary: float | None; y_boundary: float | None
    x_boundary_label: str; y_boundary_label: str; single_condition_q_min_w: float | None = None; front_is_coarse: bool = False

@dataclass(frozen=True, slots=True)
class FailedCandidateItem:
    index: int; failure_kind: str; failure_label: str; reason: str; params_text: str; detail_text: str

@dataclass(frozen=True, slots=True)
class ParametricSelectedDetails:
    governing_lines: tuple[tuple[str, str], ...]; param_lines: tuple[tuple[str, str], ...]; condition_summary: str; condition_share: str
    condition_cells: tuple[ConditionCell, ...]; flip_reasons: tuple[str, ...]; accuracy_text: str

@dataclass(frozen=True, slots=True)
class QuickToBoSeed:
    conditions: tuple[dict[str, Any], ...]; solid_density_kg_m3: float; arrangement: str; active_variables: tuple[str, ...]
    bounds: dict[str, tuple[float, float]]; initial_candidate: dict[str, float]; dp_display_lines: tuple[str, ...]; banner_text: str

def _fine_check(report: Mapping[str, Any], idx: Any) -> Mapping[str, Any] | None:
    return fc if isinstance(report.get("fine_checks"), Mapping) and isinstance(fc := report["fine_checks"].get(str(idx)), Mapping) else None

def _opt_float(val: Any, *, positive: bool = False) -> float | None:
    return float(val) if (not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)) and (not positive or float(val) > 0.0)) else None

def is_parametric_report(report: Any) -> bool:
    return isinstance(report, Mapping) and report.get("format") == PARAMETRIC_OPTIMIZATION_FORMAT

def failure_kind_label(kind: Any) -> str:
    return FAILURE_KIND_LABELS_ZH[str(kind) if kind in FAILURE_KIND_LABELS_ZH else "other"]

def _recommended_set(report: Mapping[str, Any]) -> set[int]:
    if isinstance(rec := report.get("recommended_indices"), Sequence):
        return {int(i) for i in rec}
    return {int(i) for i in ver} if isinstance(ver := report.get("verified_pareto_indices"), Sequence) and str(report.get("recommendation_track") or "") in ("formal", "exploration") else set()

def resolve_point_display_role(report: Mapping[str, Any], row: Mapping[str, Any]) -> str:
    st = str(row.get("point_verification_status") or "pending_fine_check")
    if st in (*_BAD_ROLES, "pending_fine_check"):
        return st
    track, idx, rec_ids = str(report.get("recommendation_track") or "not_final_checked"), int(row.get("index", -1)), _recommended_set(report)
    if st == "passed_formal" and track == "formal" and idx in rec_ids: return "recommended_formal"
    if st == "passed_exploration" and track == "exploration" and idx in rec_ids: return "recommended_exploration"
    return "verified_not_recommended" if st in ("passed_formal", "passed_exploration") else "pending_fine_check"

def point_display_badge(report: Mapping[str, Any], row: Mapping[str, Any]) -> PointBadge:
    role = resolve_point_display_role(report, row)
    if fixed := {"recommended_formal": ("正式推荐", "ok", 600, False), "recommended_exploration": ("探索推荐", "warn", 800, True), "pending_fine_check": ("待核", "sub", 500, False)}.get(role):
        return PointBadge(role, *fixed)
    if role == "verified_not_recommended":
        st, track = str(row.get("point_verification_status") or ""), str(report.get("recommendation_track") or "not_final_checked")
        lbl = ("已核（探索·待正式终验）" if st == "passed_exploration" else "已核（待终验）") if track in ("not_final_checked", "pending_fine_check") else "已核（未入选推荐）"
        return PointBadge(role, lbl, "sub", 500, False)
    return PointBadge(role, POINT_VERIFICATION_LABELS_ZH.get(role, "细网异常"), "err", 600, False)

def recommendation_track_badge(report: Mapping[str, Any]) -> PointBadge:
    track = str(report.get("recommendation_track") or "not_final_checked")
    tone, weight, bold = {"exploration": ("warn", 800, True), "formal": ("ok", 600, False), "none": ("err", 600, False)}.get(track, ("sub", 500, False))
    return PointBadge(track, str(report.get("recommendation_label_zh") or RECOMMENDATION_LABELS_ZH.get(track, track)), tone, weight, bold)

def read_accuracy_statement(report: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return rec if isinstance(report, Mapping) and isinstance(rec := report.get("per_side_accuracy_statement"), Mapping) and rec else PER_SIDE_ACCURACY_STATEMENT

def format_accuracy_summary(report: Mapping[str, Any] | None) -> str:
    stmt = read_accuracy_statement(report)
    return "\n".join(str(sec.get("note_zh") or sec.get("note_en")).strip() for k in ("air_side", "water_side", "core_and_transfer_scope") if isinstance(sec := stmt.get(k), Mapping) and (sec.get("note_zh") or sec.get("note_en"))) or "—"

def read_fine_check_tolerances(report: Mapping[str, Any] | None, *, design_index: int | None = None) -> tuple[float, float]:
    q_tol = dp_tol = None
    if isinstance(report, Mapping):
        for src in (*((_fine_check(report, design_index),) if design_index is not None else ()), report.get("fine_check_config"), report.get("fine_check")):
            if isinstance(src, Mapping):
                q_tol = q_tol if q_tol is not None else _opt_float(src.get("fine_metric_tol"), positive=True)
                dp_tol = dp_tol if dp_tol is not None else _opt_float(src.get("fine_dp_metric_tol"), positive=True)
    return (q_tol if q_tol is not None else float(FINE_METRIC_TOL), dp_tol if dp_tol is not None else float(FINE_DP_METRIC_TOL))

def format_fine_check_tolerance_text(report: Mapping[str, Any] | None, *, design_index: int | None = None) -> str:
    q_tol, dp_tol = read_fine_check_tolerances(report, design_index=design_index)
    return f"Q/出口温度 ≤ {q_tol * 100.0:g}% · 压降 ≤ {dp_tol * 100.0:g}%"

def usable_fraction_summary(report: Mapping[str, Any]) -> str:
    n_u, n_e, frac = int(report.get("n_usable") or 0), int(report.get("n_evaluated") or 0), _opt_float(report.get("usable_fraction"))
    return f"{n_u}/{n_e} ({f'{100.0 * frac:.1f}%' if frac is not None else (f'{100.0 * n_u / n_e:.1f}%' if n_e > 0 else '—')})"

def _active_grid_snapshot(report: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[str, Mapping[str, Any], Mapping[str, Any]]:
    idx, st, fine_obj = int(row.get("index", -1)), str(row.get("point_verification_status") or ""), row.get("fine_objectives")
    fc = _fine_check(report, idx)
    if st in ("passed_formal", "passed_exploration") and isinstance(fine_obj, Mapping):
        if fc is not None and isinstance(fc.get("fine_constraint_checks"), Mapping): return "fine", fine_obj, fc["fine_constraint_checks"]
        if fc is None and not (isinstance(row.get("constraint_checks"), Mapping) and row["constraint_checks"]): return "fine", fine_obj, {}
    return "coarse", row.get("objectives") or {}, row.get("constraint_checks") or {}

def parametric_axis_spec(report: Mapping[str, Any]) -> ParametricAxisSpec:
    req = report.get("parametric_requirements") or {}
    mode = str(req.get("objective_mode") or report.get("objective_mode") or "pareto_q_dp")
    n_cond, has_q_min, agg = (len(report.get("conditions") or ()) or len(req.get("conditions") or ())), bool(req.get("has_q_min")), str(req.get("heat_aggregation") or "worst_ratio")
    fc = not bool(set(report.get("verified_pareto_indices") or ()) & _recommended_set(report))
    if mode in ("min_mass", "min_volume"):
        is_m = mode == "min_mass"
        return ParametricAxisSpec("parametric_mass" if is_m else "parametric_volume", mode, "← 可行 (0%)     最大约束违反量 [%]", "← 更轻     芯体质量 m [kg]" if is_m else "← 更小     外包体积 V [L]", 0.0, None, "可行边界 0%", "", None, fc)
    x_lbl = "← 压降更低     最紧压降限值占用比 R [1]"
    if n_cond <= 1 and has_q_min:
        q_min = _opt_float(next(iter((req.get("conditions") or {}).values()), {}).get("Q_min_W"), positive=True) if isinstance(req.get("conditions"), Mapping) else None
        return ParametricAxisSpec("parametric_pareto", mode, x_lbl, "换热量 Q [W]（达标比 Q/Q_min）", 1.0, q_min if q_min is not None else 1.0, "压降上限 R=1", "换热下限 Q_min" if q_min is not None else "达标线 U=1", q_min, fc)
    if n_cond <= 1: return ParametricAxisSpec("parametric_pareto", mode, x_lbl, "换热量 Q [W]", 1.0, None, "压降上限 R=1", "", None, fc)
    if has_q_min: return ParametricAxisSpec("parametric_pareto", mode, x_lbl, "最坏工况换热达标比 Q/Q_min [1]" if agg == "worst_ratio" else "多工况均值换热达标比 Q/Q_min [1]", 1.0, 1.0, "压降上限 R=1", "达标线 U=1", None, fc)
    return ParametricAxisSpec("parametric_pareto", mode, x_lbl, "多工况平均换热量 Q [W]", 1.0, None, "压降上限 R=1", "", None, fc)

def parametric_condition_header(report: Mapping[str, Any]) -> tuple[str, str]:
    req = report.get("parametric_requirements") or {}
    mode, n_cond = str(req.get("objective_mode") or report.get("objective_mode") or "pareto_q_dp"), (len(report.get("conditions") or ()) or len(req.get("conditions") or ()))
    if mode in ("min_mass", "min_volume"): return "逐项达标", "逐项约束"
    if n_cond <= 1: return "当前工况", ""
    if bool(req.get("has_q_min")): return ("最弱工况达标比", "按最弱工况取最小") if str(req.get("heat_aggregation") or "worst_ratio") == "worst_ratio" else (f"{n_cond} 工况均值达标比", f"各占 1/{n_cond}")
    return f"{n_cond} 工况平均换热量", f"各占 1/{n_cond}"

def _xy_for_obj(obj: Mapping[str, Any], axis: ParametricAxisSpec) -> tuple[float, float]:
    if axis.objective_mode in ("min_mass", "min_volume"):
        return 100.0 * float(obj.get("max_violation") or 0.0), (float(obj.get("core_mass_kg", 0.0)) if axis.objective_mode == "min_mass" else 1000.0 * float(obj.get("envelope_volume_m3", 0.0)))
    r_v, u_v = float(obj.get("R", 0.0)), float(obj.get("U", 0.0))
    return r_v, (u_v * axis.single_condition_q_min_w if axis.single_condition_q_min_w is not None else u_v)

def parametric_front_xy(report: Mapping[str, Any], axis: ParametricAxisSpec) -> tuple[tuple[float, float], ...]:
    if axis.plot_mode != "parametric_pareto" or not axis.front_is_coarse: return ()
    front_ids = set(report.get("coarse_pareto_indices") or report.get("pareto_indices") or ())
    return tuple(sorted((_xy_for_obj(row["objectives"], axis) for pos, row in enumerate(report.get("history") or ()) if isinstance(row, Mapping) and row.get("status") == "completed" and row.get("objectives") and int(row.get("index", pos)) in front_ids and resolve_point_display_role(report, row) not in _BAD_ROLES), key=lambda xy: (xy[0], -xy[1])))

def build_parametric_points(report: Mapping[str, Any]) -> tuple[list[ParetoPoint], list[int], ParametricAxisSpec]:
    axis = parametric_axis_spec(report)
    front_ids = (set(report.get("verified_pareto_indices") or ()) & _recommended_set(report)) or set(report.get("coarse_pareto_indices") or report.get("pareto_indices") or ())
    points, front_pos, pos_x = [], [], {}
    for pos, row in enumerate(report.get("history") or ()):
        if not isinstance(row, Mapping) or row.get("status") != "completed": continue
        grid_kind, obj, _ = _active_grid_snapshot(report, row)
        if not obj: continue
        idx, badge, role, (x, y) = int(row.get("index", pos)), point_display_badge(report, row), resolve_point_display_role(report, row), _xy_for_obj(obj, axis)
        g_lbl = "细网" if grid_kind == "fine" else "粗网"
        if axis.objective_mode in ("min_mass", "min_volume"):
            is_m = axis.objective_mode == "min_mass"
            callout = f"{badge.label} ({g_lbl}) · {'质量' if is_m else '体积'} {val_unit(f'{y:.3f}', 'kg' if is_m else 'L')} · 违反量 {val_unit(f'{x:.2f}', '%')}"
        elif axis.single_condition_q_min_w is not None:
            callout = f"{badge.label} ({g_lbl}) · Q {val_unit(f'{y:.0f}', 'W')} (Q/Q_min={float(obj.get('U', 0.0)):.3f}) · R={x:.3f}"
        else:
            callout = f"{badge.label} ({g_lbl}) · U={val_unit(f'{y:.0f}', 'W') if obj.get('heat_objective_unit') == 'W' else f'{y:.3f}'} · R={x:.3f}"
        on_front = idx in front_ids and role not in _BAD_ROLES
        points.append(ParetoPoint(idx, x, y, str(row.get("phase") or ""), on_front, False, bool(obj.get("feasible", row.get("feasible", False))), role, callout))
        pos_x[pos] = _xy_for_obj(row.get("objectives") or {}, axis)[0] if axis.front_is_coarse else x
        if on_front: front_pos.append(pos)
    front_pos.sort(key=lambda p: pos_x.get(p, 0.0))
    return points, front_pos, axis

def failed_candidates(report: Mapping[str, Any]) -> list[FailedCandidateItem]:
    items: list[FailedCandidateItem] = []
    for pos, row in enumerate(report.get("history") or ()):
        if not isinstance(row, Mapping) or row.get("status") != "failed": continue
        idx, kind, reason, batch, params = int(row.get("index", pos)), str(row.get("failure_kind") or "other"), str(row.get("reason") or "求解失败"), row.get("batch"), row.get("params")
        label = failure_kind_label(kind)
        c_notes = [f"{c.get('condition_id')}: {c.get('reason')}" if c.get("condition_id") else str(c.get("reason")) for c in (batch.get("conditions") or () if isinstance(batch, Mapping) else ()) if isinstance(c, Mapping) and c.get("status") == "failed" and (c.get("condition_id") or c.get("reason"))]
        p_txt = (" · ".join(f"{s}={num:.4g}{(' ' + u) if u else ''}" for k, (s, u) in _PARAM_SHORT.items() if k in params and (num := _opt_float(params[k])) is not None) or "—") if isinstance(params, Mapping) and params else "—"
        items.append(FailedCandidateItem(idx, kind, label, c_notes[0] if c_notes else reason, p_txt, f"方案 #{idx} · {label}\n参数：{p_txt}\n原因：{'; '.join(c_notes) if c_notes else reason}"))
    return items

def format_failure_counts(report: Mapping[str, Any]) -> str:
    return " · ".join(f"{FAILURE_KIND_LABELS_ZH[k]} {int(counts[k])}" for k in _FAILURE_KINDS if int(counts.get(k) or 0) > 0) if isinstance(counts := report.get("failure_counts"), Mapping) else ""

def parametric_plot_title_note(report: Mapping[str, Any]) -> str:
    n_fail, note = int(report.get("n_failed") or 0), f"可用率 {usable_fraction_summary(report)}"
    return f"{note} · {n_fail} 失败（右侧列表，图上不编造坐标）" if n_fail > 0 else note

def parametric_live_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    mode = str((report.get("parametric_requirements") or {}).get("objective_mode") or report.get("objective_mode") or "pareto_q_dp")
    feas = [r for r in (report.get("history") or ()) if isinstance(r, Mapping) and r.get("status") == "completed" and r.get("feasible") is True]
    if mode == "min_mass": cap, val = "最优质量 [kg]", f"{min(float(r['objectives']['core_mass_kg']) for r in feas):.3f}" if feas else "暂无可行"
    elif mode == "min_volume": cap, val = "最小体积 [L]", f"{1000.0 * min(float(r['objectives']['envelope_volume_m3']) for r in feas):.3f}" if feas else "暂无可行"
    else: cap, val = "可行极值（不同方案）", ((f"最低 R={min(float(r['objectives']['R']) for r in feas):.3f} · 最高 U=" + (f"{max(float(r['objectives']['U']) for r in feas):.0f} W" if feas[0]["objectives"].get("heat_objective_unit") == "W" else f"{max(float(r['objectives']['U']) for r in feas):.3f}")) if feas else "暂无可行")
    extra = []
    if isinstance(ps := report.get("analytic_prescreen"), Mapping) and ps.get("total_tested"):
        extra.append(f"第 1 层 解析预筛排除率：{100.0 * float(ps.get('analytic_exclusion_ratio') or 0.0):.1f}% ({int(ps.get('total_excluded_analytic') or 0)}/{int(ps['total_tested'])})")
    if isinstance(fms := report.get("failure_model_summary"), Mapping):
        raw_m, act, fb = str(fms.get("model") or SOBOL_FAILURE_MODEL), int(fms.get("active_iterations") or 0), int(fms.get("fallback_iterations") or 0)
        extra.append(f"第 2 层 失败模型（{_FAILURE_MODEL_LABELS_ZH.get(raw_m, raw_m)}）：{'未激活' if act == 0 else f'已激活 {act} 轮' + (f'（可行优先 {fb} 轮）' if fb else '')}")
    if fail_txt := format_failure_counts(report): extra.append(f"失败分类：{fail_txt}")
    return {"best_caption": cap, "best_value": val, "usable_caption": "可用率", "usable_value": usable_fraction_summary(report), "extra_lines": extra}

def parametric_readout_spec(report: Mapping[str, Any], selected_pos: int | None, *, is_idle: bool, eta_text: str, action_notice: ReadoutNotice | None = None) -> tuple[list[ReadoutItem], ReadoutNotice | None]:
    n_e, b, n_f, n_fail, track = report.get("n_evaluated"), report.get("design_budget"), report.get("n_feasible"), int(report.get("n_failed") or 0), recommendation_track_badge(report)
    items = [ReadoutItem("已评估", f"{n_e} / {b}" if isinstance(n_e, int) and isinstance(b, int) else "—"), ReadoutItem("可用率", usable_fraction_summary(report)), ReadoutItem("可行", str(n_f) if isinstance(n_f, int) else "—")]
    if not is_idle: items.extend((ReadoutItem("失败", str(n_fail), tone="warn" if n_fail else "fg"), ReadoutItem("剩余时间", eta_text)))
    else:
        items.append(ReadoutItem("推荐轨道", track.label, tone=track.tone))
        history = report.get("history") or ()
        if selected_pos is not None and 0 <= selected_pos < len(history) and (obj := _active_grid_snapshot(report, history[selected_pos])[1]):
            idx, mode = int(history[selected_pos].get("index", selected_pos)), str(obj.get("objective_mode") or report.get("objective_mode") or "pareto_q_dp")
            items.append(ReadoutItem(f"方案 #{idx} 质量", f"{float(obj['core_mass_kg']):.3f}", "kg") if mode == "min_mass" else (ReadoutItem(f"方案 #{idx} 体积", f"{1000.0 * float(obj['envelope_volume_m3']):.3f}", "L") if mode == "min_volume" else ReadoutItem(f"方案 #{idx} R", f"{float(obj['R']):.3f}")))
    return items, action_notice or {"cancelled": ReadoutNotice("已取消", "保留已完成样本", kind="warn"), "paused": ReadoutNotice("已暂停", "已保存检查点，可继续任务", kind="warn"), "failed": ReadoutNotice("运行中止", str(report.get("reason") or "详见状态记录"), kind="err")}.get(str(report.get("status") or ""))

def _extract_low_re(report: Mapping[str, Any], row: Mapping[str, Any], idx: int, *, grid_kind: str) -> tuple[float | None, float | None]:
    fc = _fine_check(report, idx)
    lr = fc.get("low_re_heat_share") if fc and isinstance(fc.get("low_re_heat_share"), Mapping) else None
    for src in ((row.get("fine_low_re_heat_share_max"), lr.get("fine_max") if lr else None) if grid_kind == "fine" else ((lr.get("raw_coarse_max"), lr.get("coarse_max")) if lr else ())):
        if isinstance(src, Mapping) and ((a := _opt_float(src.get("A"))) is not None or _opt_float(src.get("B")) is not None):
            return a, _opt_float(src.get("B"))
    if grid_kind == "fine" or not isinstance(ce := row.get("condition_eligibility"), Mapping): return None, None
    vals = {s: [v for e in ce.values() if isinstance(e, Mapping) and isinstance(d := e.get("low_re_heat_share"), Mapping) and (v := _opt_float(d.get(s))) is not None] for s in "AB"}
    return (max(vals["A"]) if vals["A"] else None, max(vals["B"]) if vals["B"] else None)

def build_parametric_selected_data(report: Mapping[str, Any], history_pos: int, plot_indices: Sequence[int]) -> tuple[SelectedDesignData, PointBadge, str, ParametricSelectedDetails]:
    history = report["history"]
    row, axis = history[history_pos], parametric_axis_spec(report)
    idx, (grid_kind, obj, checks) = int(row.get("index", history_pos)), _active_grid_snapshot(report, row)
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
    raw_st, (q_tol, dp_tol) = POINT_VERIFICATION_LABELS_ZH.get(str(row.get("point_verification_status") or "pending_fine_check"), "待核"), read_fine_check_tolerances(report, design_index=idx)
    spec_rows = [
        SpecRow("当前网格", "细网复核" if grid_kind == "fine" else "粗网评估"),
        SpecRow("验证状态", badge.label if badge.label == raw_st else f"{badge.label} · {raw_st}", status_kind=badge.tone if badge.tone in ("ok", "warn", "err") else "idle", tone=badge.tone),
        SpecRow("细网容差", f"Q/T ≤ {q_tol * 100.0:g}% · ΔP ≤ {dp_tol * 100.0:g}%"),
        SpecRow("低 Re 占比", f"A {f'{100.0 * lr_a:.2f}%' if lr_a is not None else '—'} · B {f'{100.0 * lr_b:.2f}%' if lr_b is not None else '—'}"),
    ]
    if axis.objective_mode in ("min_mass", "min_volume") and (m_vals := [v for e in checks.values() if isinstance(e, Mapping) and (v := _opt_float(e.get("max_residual"))) is not None] + [v for raw in (obj["analytic_residuals"].values() if isinstance(obj.get("analytic_residuals"), Mapping) else ()) if (v := _opt_float(raw)) is not None]):
        spec_rows.append(SpecRow("同网有符号裕量", val_unit(signed(100.0 * max(m_vals), "+.2f"), "%")))
    front_items = tuple(FrontListItem(int(history[p].get("index", p)), pv, f"{pv:.3f}", hb.label, hb.tone if hb.tone in ("ok", "warn", "err") else "sub") for p in plot_indices for ho, hb in (((history[p].get("objectives") or {}) if axis.front_is_coarse else _active_grid_snapshot(report, history[p])[1], point_display_badge(report, history[p])),) for pv in (float(ho.get("core_mass_kg", 0.0)) if axis.objective_mode == "min_mass" else (1000.0 * float(ho.get("envelope_volume_m3", 0.0)) if axis.objective_mode == "min_volume" else float(ho.get("R", 0.0))),))
    raw_m, rnd_m = (row.get("params") if isinstance(row.get("params"), Mapping) else {}), (row.get("rounded_params") if isinstance(row.get("rounded_params"), Mapping) else {})
    param_lines = tuple((lbl, f"{r_n:.4g}{u_s}（原值 {o_n:.4g}{u_s}）" if (r_n is not None and o_n is not None and not math.isclose(r_n, o_n, rel_tol=1e-9, abs_tol=1e-9)) else f"{(r_n if r_n is not None else o_n):.4g}{u_s}") for k, (lbl, u) in _PARAM_SHORT.items() for r_n, o_n, u_s in ((_opt_float(rnd_m.get(k)) if k in rnd_m else None, _opt_float(raw_m.get(k)) if k in raw_m else None, f" {u}" if u else ""),) if r_n is not None or o_n is not None)
    cond_cells = tuple(ConditionCell(cid, c.get("mass_flow_A_kg_s"), c.get("mass_flow_B_kg_s"), f"A {float(c['mass_flow_A_kg_s']):.4f} · B {float(c['mass_flow_B_kg_s']):.4f} kg/s" + (f"\nQ {float(ck.get('Q_W', 0.0)):.0f} W · ΔP_A {float(ck.get('dP_A_Pa', 0.0)):.0f} Pa · ΔP_B {float(ck.get('dP_B_Pa', 0.0)):.0f} Pa" if isinstance(ck := (checks.get(cid) if isinstance(checks, Mapping) else None), Mapping) else "")) for c in (report.get("conditions") or ()) for cid in (str(c.get("condition_id") or "—"),))
    fc, (cond_sum, cond_share) = _fine_check(report, idx), parametric_condition_header(report)
    details = ParametricSelectedDetails((("换热控制", str(obj.get("governing_heat_condition") or "—")), ("压降控制", f"{obj.get('governing_dp_condition') or '—'} / {obj.get('governing_dp_side') or '—'}")), param_lines, cond_sum, cond_share, cond_cells, tuple(str(r) for r in (fc.get("flip_reasons") or ())) if fc else (), format_accuracy_summary(report))
    return SelectedDesignData(idx, objectives, tuple(spec_rows), front_items, (), badge.label, front_title, front_sort, "mass_requirements" if axis.objective_mode != "pareto_q_dp" else "mean", True, False, False), badge, tol_text, details

def all_failed_card_details(report: Mapping[str, Any]) -> dict[str, str]:
    st, fail_txt, usable = str(report.get("status") or ""), format_failure_counts(report), usable_fraction_summary(report)
    if st in ("paused", "cancelled"):
        is_p = st == "paused"
        return {"title": "搜索已暂停（暂无可用设计）" if is_p else "搜索已取消（暂无可用设计）", "usable": usable, "stop_reason": "已保存检查点，可点击页首「继续已有任务…」恢复" if is_p else "用户已取消运行，尚未产生可用设计", "failure_breakdown": fail_txt or "无失败记录"}
    k_stop = int(report.get("max_consecutive_failures") or DEFAULT_CONSECUTIVE_FAILURE_STOP)
    stop = {"consecutive_non_analytic_failures": f"连续 {k_stop} 次非解析失败 (K_fail_stop)", "insufficient_usable_initial_designs": "初始可用设计不足（贝叶斯优化至少需要 2 个不同可用初始点）", "candidate_pool_exhausted": "候选池耗尽（无剩余解析可行点）", "fatal_error": "遇到致命运行错误"}.get(str(report.get("stop_reason") or "")) or str(report.get("reason") or "未产生可用候选")
    return {"title": "未获得可用设计", "usable": usable, "stop_reason": stop, "failure_breakdown": fail_txt or "详见右侧失败候选列表"}

def can_run_single_fine_check(report: Mapping[str, Any] | None, row: Mapping[str, Any] | None) -> bool:
    return bool(is_parametric_report(report) and report.get("status") == "completed" and isinstance(row, Mapping) and row.get("status") == "completed" and not isinstance(idx := row.get("index"), bool) and isinstance(idx, int) and idx >= 0 and str(row.get("point_verification_status") or "pending_fine_check") == "pending_fine_check" and _fine_check(report, idx) is None)

def has_completed_fine_grid(report: Mapping[str, Any] | None, row: Mapping[str, Any] | None, condition_id: str | None) -> bool:
    if not is_parametric_report(report) or not isinstance(row, Mapping) or row.get("status") != "completed" or not isinstance(condition_id, str) or not condition_id.strip(): return False
    fc = _fine_check(report, row.get("index"))
    if fc is None or (isinstance(rnd := fc.get("rounding"), Mapping) and not rnd.get("analytic_feasible")): return False
    return isinstance(fb := row.get("fine_batch"), Mapping) and isinstance(fb.get("conditions"), Sequence) and any(isinstance(c, Mapping) and c.get("condition_id") == condition_id and c.get("status") == "completed" for c in fb["conditions"])

def preset_from_loaded_parametric_design(window, cfg: Any) -> dict[str, Any]:
    if not getattr(cfg, "is_3d", False): raise ValueError("参数优化设计仅支持载入三维 (3D) 算例")
    snapshot, fixed_cells = cfg.to_dict(), (list(cfg.flags.fixed_port_x_cells) if cfg.flags.fixed_port_x_cells is not None else None)
    combos = {"combo_dim": 1, "combo_zone_axis": 0, "combo_tpms": window.combo_tpms.findText(cfg.geometry.tpms), "combo_grid": 2 if fixed_cells is not None else window.combo_grid.findData(bool(cfg.flags.port_wall_refine)), "combo_df_mode": window.combo_df_mode.findData(cfg.df_mode), "combo_sco2_nu_mode": window.combo_sco2_nu_mode.findData(cfg.sco2_nu.mode)}
    if any(combos[k] < 0 for k in ("combo_tpms", "combo_df_mode", "combo_sco2_nu_mode", "combo_grid")): raise ValueError("当前界面缺少与载入算例匹配的选项")
    for side in "AB":
        fl, cb_fl = getattr(cfg, f"fluid_{side}"), getattr(window, f"combo_fluid{side}")
        labels = [cb_fl.itemText(i).lower().replace("₂", "2") for i in range(cb_fl.count())]
        if fl.type not in labels: raise ValueError(f"当前界面不支持流体 {side}：{fl.type}")
        combos[f"combo_fluid{side}"] = labels.index(fl.type)
        combos[f"combo_inlet_mode{side}"] = getattr(window, f"combo_inlet_mode{side}").findData("mass_flow" if fl.mass_flow_kg_s is not None else "velocity")
        combos[f"combo_dir{side}"] = int(getattr(cfg, f"bc_{side}").dir)
    edits = {name: ("" if (v := snapshot[sec][key]) is None else (format(v, ".17g") if isinstance(v, float) else str(v))) for name, spec in LINE_EDITS.items() for sec, key in (spec.path.split("."),)}
    preset: dict[str, Any] = {"line_edits": edits, "combos": combos, "checks": {"chk_zones": False, "chk_allow_extrap": bool(cfg.extrap.allow)}, "zone_inputs": {"rows": [], "grid_nx": 2, "pareto_x_decision": None, "pareto_y_trans_inlet": float(cfg.zones.pareto_y_trans_inlet), "pareto_y_trans_outlet": float(cfg.zones.pareto_y_trans_outlet)}, "continuous_field": None, "sco2_nu_parameters": asdict(cfg.sco2_nu) if cfg.sco2_nu.mode == "experimental" else {}, "temp_unit": "K"}
    return {**preset, "fixed_port_x_cells": fixed_cells} if fixed_cells is not None else preset

def build_quick_to_bo_seed(design: Any, cases: Sequence[Any], params: Mapping[str, Any], *, case_fluid_a: str, case_fluid_b: str) -> QuickToBoSeed:
    case_list = list(cases or ())
    if not (1 <= len(case_list) <= 4): raise ValueError(f"参数优化支持 1 至 4 个工况，当前快速设计包含 {len(case_list)} 个工况")
    for c in case_list:
        hf, cf = str(getattr(c, "hot_fluid", "")).strip().lower(), str(getattr(c, "cold_fluid", "")).strip().lower()
        if hf != case_fluid_a or cf != case_fluid_b: raise ValueError(f"快速设计工况 {getattr(c, 'case', '—')} 的流体（热侧 {hf} / 冷侧 {cf}）与当前算例页流体（A 侧 {case_fluid_a} / B 侧 {case_fluid_b}）不一致，请先在算例页切换对应流体后再转入。")
    if (rho_s := _opt_float(params.get("rho_s"), positive=True)) is None: raise ValueError("快速设计实体密度无效，无法转入参数优化")
    arr = str(params.get("arrangement") or getattr(design, "arrangement", "cross") or "cross")
    if arr not in ("cross", "counter"): raise ValueError(f"不支持的流动布置：{arr}")
    l_val, t_val = _opt_float(getattr(design, "l", None), positive=True), _opt_float(getattr(design, "t", None), positive=True)
    if l_val is None or t_val is None: raise ValueError("快速设计胞元参数无效，无法转入参数优化")
    dom = load_preparation_df_parameters()["domain"]
    l_lo, l_hi, t_lo, t_hi = float(dom["L_nodes_mm"][0]), float(dom["L_nodes_mm"][-1]), float(dom["t_nodes_mm"][0]), float(dom["t_nodes_mm"][-1])
    if not (l_lo <= l_val <= l_hi) or not (t_lo <= t_val <= t_hi): raise ValueError(f"快速设计胞元尺寸 ({l_val:g} / {t_val:g} mm) 超出后端标定域 L ∈ [{l_lo:g}, {l_hi:g}] mm, t ∈ [{t_lo:g}, {t_hi:g}] mm")
    backend_rows, gui_rows, dp_lines, duty_kinds = [], [], [], []
    for c in case_list:
        cid = f"C{c.case}"
        b_row = {"condition_id": cid, "T_in_A_K": float(c.T_in_h), "P_in_A_Pa": float(c.P_in_h), "mass_flow_A_kg_s": float(c.mdot_h), "T_in_B_K": float(c.T_in_c), "P_in_B_Pa": float(c.P_in_c), "mass_flow_B_kg_s": float(c.mdot_c)}
        backend_rows.append(b_row)
        dp_a_f, dp_b_f = _opt_float(getattr(c, "dPlim_h", None), positive=True), _opt_float(getattr(c, "dPlim_c", None), positive=True)
        dp_a_pa, dp_b_pa = (dp_a_f * float(c.P_in_h) if dp_a_f is not None else None), (dp_b_f * float(c.P_in_c) if dp_b_f is not None else None)
        dp_lines.append(f"{cid}：A(热) {f'{dp_a_f * 100.0:g}% → {dp_a_pa:.6g} Pa' if dp_a_pa is not None else '未设定（请手填）'} · B(冷) {f'{dp_b_f * 100.0:g}% → {dp_b_pa:.6g} Pa' if dp_b_pa is not None else '未设定（请手填）'}")
        duty_kinds.extend(lbl for attr, lbl in (("dT", "热侧温降 dT_h"), ("Q", "热侧放热量 Q")) if getattr(c, attr, None) is not None and lbl not in duty_kinds)
        gui_rows.append({"condition_id": cid, **{k: format(v, ".17g") for k, v in b_row.items() if k != "condition_id"}, "dP_A_max_Pa": "" if dp_a_pa is None else format(dp_a_pa, ".17g"), "dP_B_max_Pa": "" if dp_b_pa is None else format(dp_b_pa, ".17g"), "Q_min_W": ""})
    study.validate_condition_table({"conditions": backend_rows})
    study.validate_condition_air_pressures(backend_rows, case_fluid_a, case_fluid_b, error_text=air_pressure_limit_error_zh)
    win = lambda val, half, lo_l, hi_l: (lo, hi) if (hi := min(hi_l, math.ceil((val + half) * 100.0 - 1e-12) / 100.0)) > (lo := max(lo_l, math.floor((val - half) * 100.0 + 1e-12) / 100.0)) else (lo_l, hi_l)
    bounds = {"L_cell_mm": win(l_val, 1.0, l_lo, l_hi), "t_wall_mm": win(t_val, 0.1, t_lo, t_hi)}
    lx, s_v = _opt_float(getattr(design, "Lx", None), positive=True), _opt_float(getattr(design, "s", None), positive=True)
    h_v = _opt_float(getattr(design, "height", None), positive=True) or s_v
    env_txt = f" 快速设计外包参考 {lx * 1e3:.0f}×{s_v * 1e3:.0f}×{h_v * 1e3:.0f} mm（未改动算例页外包）" if (lx and s_v and h_v) else ""
    banner = "\n".join((f"来自快速设计初值：L={l_val:g} mm, t={t_val:g} mm · 范围 L [{bounds['L_cell_mm'][0]:g}, {bounds['L_cell_mm'][1]:g}] mm, t [{bounds['t_wall_mm'][0]:g}, {bounds['t_wall_mm'][1]:g}] mm", f"压降上限按同侧入口绝压换算：{'；'.join(dp_lines)}", f"提示：未将快速设计的{' / '.join(duty_kinds) if duty_kinds else 'dT / 热侧 Q'}转为冷侧 Q_min_W（已留空，可按需手填）。{env_txt}"))
    return QuickToBoSeed(tuple(gui_rows), rho_s, arr, ("L_cell_mm", "t_wall_mm"), bounds, {"L_cell_mm": l_val, "t_wall_mm": t_val}, tuple(dp_lines), banner)
