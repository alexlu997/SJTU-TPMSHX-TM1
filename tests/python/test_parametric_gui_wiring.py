"""Headless Qt regression tests for PR 5a parametric 3D BO GUI wiring."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import pytest

from tm1.applications.gui.ui import optimize_panel as panel
from tm1.applications.gui.ui.builders_sidebar import refresh_header_status
from tm1.applications.gui.ui.parametric_opt_state import FAILURE_KIND_LABELS_ZH
from tm1.applications.optimization.parametric_objectives import DEFAULT_SOLID_DENSITY_KG_M3
from tm1.applications.optimization.parametric_optimizer import _FAILURE_KINDS
from tm1.applications.protocol.catalog import Catalog
from tm1.model_configs.model_parameters import air_max_pressure_pa
from tm1.postprocess.verification_policy import FINE_DP_METRIC_TOL, FINE_METRIC_TOL, PER_SIDE_ACCURACY_STATEMENT
from tests.python.gui_io_support import win as win
from tests.python.gui_worker_support import _wait_for, controlled_job


@pytest.fixture
def window(win):
    win.case_files.load_named_preset("Shanghai (3D Gyroid)")
    page = win.optimization
    page.set_optimization_mode("continuous")
    win._continuous_field_spec = None
    win.chk_zones.setChecked(False)
    page.conditions = None
    page.mass_requirements = None
    return win


def _parametric_report(
    *,
    objective_mode: str = "pareto_q_dp",
    n_conditions: int = 2,
    has_q_min: bool = True,
    heat_aggregation: str = "worst_ratio",
    status: str = "completed",
    stage: str = "finished",
    history: list[dict[str, Any]] | None = None,
    fine_check_config: dict[str, Any] | None = None,
    fine_checks: dict[str, Any] | None = None,
    recommendation_track: str = "exploration",
    stop_reason: str | None = None,
    per_side_accuracy_statement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    conds = []
    req_conds: dict[str, dict[str, Any]] = {}
    for i in range(1, n_conditions + 1):
        cid = f"C{i}"
        conds.append({
            "condition_id": cid,
            "config": {},
            "mass_flow_A_kg_s": 0.02 * i,
            "mass_flow_B_kg_s": 0.08 * i,
        })
        lim: dict[str, Any] = {"dP_A_max_Pa": 25000.0, "dP_B_max_Pa": 15000.0}
        if has_q_min:
            lim["Q_min_W"] = 60000.0
        req_conds[cid] = lim

    if history is None:
        checks = {
            c["condition_id"]: {
                "Q_W": 69000.0, "Q_hot_W": 69200.0, "dP_A_Pa": 18000.0, "dP_B_Pa": 9000.0,
                "max_residual": -0.15, "feasible": True,
            }
            for c in conds
        }
        history = [
            {
                "index": 0, "phase": "initial", "status": "completed",
                "x_decision": [6.12, 0.42],
                "params": {"L_cell_mm": 6.12, "t_wall_mm": 0.42},
                "rounded_params": {"L_cell_mm": 6.1, "t_wall_mm": 0.4},
                "objectives": {
                    "objective_mode": objective_mode,
                    "U": 1.15 if has_q_min else 69000.0,
                    "R": 0.72,
                    "heat_objective_unit": "1" if has_q_min else "W",
                    "governing_heat_condition": "C1",
                    "governing_dp_condition": "C1",
                    "governing_dp_side": "A",
                    "core_mass_kg": 1.42,
                    "envelope_volume_m3": 0.0025,
                    "feasible": True,
                    "max_violation": 0.0,
                },
                "constraint_checks": checks,
                "feasible": True,
                "point_verification_status": "passed_exploration",
                "fine_low_re_heat_share_max": {"A": 0.012, "B": 0.145},
            }
        ]

    done = [r for r in history if r.get("status") == "completed"]
    failed = [r for r in history if r.get("status") == "failed"]
    n_eval = len(done) + len(failed)
    counts = {k: 0 for k in _FAILURE_KINDS}
    for row in failed:
        kind = str(row.get("failure_kind") or "other")
        counts[kind if kind in counts else "other"] += 1
    fc_cfg = fine_check_config if fine_check_config is not None else {
        "enabled": True, "k_fine": 3, "max_extra_after_flips": 2, "max_fine_checks": 5,
        "fine_metric_tol": float(FINE_METRIC_TOL), "fine_dp_metric_tol": float(FINE_DP_METRIC_TOL),
    }
    return {
        "format": "optimization_parametric_v1",
        "method": "qlognehvi" if objective_mode == "pareto_q_dp" else "qlognei",
        "dimension": 3,
        "status": status,
        "stage": stage,
        "stop_reason": stop_reason,
        "reason": None,
        "design_budget": max(n_eval, 4),
        "n_evaluated": n_eval,
        "n_usable": len(done),
        "n_failed": len(failed),
        "n_feasible": sum(1 for r in done if r.get("feasible")),
        "usable_fraction": (len(done) / n_eval) if n_eval else None,
        "failure_counts": counts,
        "objective_mode": objective_mode,
        "parametric_requirements": {
            "objective_mode": objective_mode,
            "heat_aggregation": heat_aggregation,
            "has_q_min": has_q_min,
            "solid_density_kg_m3": float(DEFAULT_SOLID_DENSITY_KG_M3),
            "material_label": "304 stainless steel",
            "conditions": req_conds,
        },
        "conditions": conds,
        "history": history,
        "pareto_indices": [r["index"] for r in done if r.get("point_verification_status") != "flipped"],
        "coarse_pareto_indices": [r["index"] for r in done],
        "verified_pareto_indices": [r["index"] for r in done if r.get("point_verification_status") in ("passed_formal", "passed_exploration")],
        "recommendation_track": recommendation_track,
        "recommendation_revision": 1,
        "fine_check_config": fc_cfg,
        "fine_checks": fine_checks or {},
        "analytic_prescreen": {"total_tested": 200, "total_excluded_analytic": 50, "analytic_exclusion_ratio": 0.25},
        "failure_model_summary": {"model": "gp_failure_handling_v1", "active_iterations": 2, "fallback_iterations": 1},
        "per_side_accuracy_statement": deepcopy(per_side_accuracy_statement or PER_SIDE_ACCURACY_STATEMENT),
    }


def test_mode_switch_preserves_d1_and_validates_parametric_schema(window):
    page = window.optimization
    assert not page.is_parametric_mode()
    assert not page._d1_config_container.isHidden()
    assert page.parametric_config.isHidden()
    d1_before = page._capture_input()

    page.set_optimization_mode("parametric")
    assert page.is_parametric_mode()
    assert page._d1_config_container.isHidden()
    assert not page.parametric_config.isHidden()

    args = page.parametric_config.build_study_arguments(page.capture_case())
    args_with_dir = dict(args, output_dir="/tmp/parametric-schema-check")
    Catalog().validate("optimization.study", "args", args_with_dir)
    assert args["format"] == "optimization_parametric_v1"
    assert args["allow_nu_re_extrapolation"] is False

    # Preset save/validate/restore persists parametric mode & draft without altering D1 keys.
    assert page.parametric_config.solid_density.value() == pytest.approx(float(DEFAULT_SOLID_DENSITY_KG_M3))
    page.parametric_config.solid_density.setValue(8050.0)
    preset = window.case_files.capture_current_preset("param-draft")
    window.case_files.validate_preset(preset, complete=True)
    page.set_optimization_mode("continuous")
    page.parametric_config.solid_density.setValue(7900.0)
    window.case_files.apply_user_preset(preset, show_notice=False)
    assert page.is_parametric_mode()
    assert page.parametric_config.solid_density.value() == pytest.approx(8050.0)
    page.parametric_config.solid_density.setValue(float(DEFAULT_SOLID_DENSITY_KG_M3))

    # Switching back to D1 keeps D1 submission bit-identical.
    page.set_optimization_mode("continuous")
    assert page._capture_input() == d1_before


def test_parametric_config_bounds_conditions_density_and_high_re_lock(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config

    assert cfg_w.solid_density.value() == pytest.approx(float(DEFAULT_SOLID_DENSITY_KG_M3))
    assert cfg_w.envelope_mode.current_value() == "fixed"
    assert not cfg_w.var_checks["L_dom_m"].isEnabled()
    assert cfg_w.active_variables() == ["L_cell_mm", "t_wall_mm"]
    assert "不可开启" in cfg_w.high_re_lock_label.text()

    # Enable variable envelope + partial ports -> all 8 variables selectable.
    cfg_w.envelope_mode.set_value("variable")
    cfg_w.port_template.setCurrentIndex(cfg_w.port_template.findData("partial_template"))
    for chk in cfg_w.var_checks.values():
        assert chk.isEnabled()
        chk.setChecked(True)
    assert len(cfg_w.active_variables()) == 8

    # Fewer than 2 active variables rejected.
    for key in cfg_w.active_variables()[1:]:
        cfg_w.var_checks[key].setChecked(False)
    with pytest.raises(ValueError, match="2–8"):
        cfg_w.build_study_arguments(page.capture_case())

    # Restore 2 cell vars, fixed envelope, and test min_volume DOF guard.
    cfg_w.envelope_mode.set_value("fixed")
    cfg_w.port_template.setCurrentIndex(cfg_w.port_template.findData("full_open"))
    cfg_w.var_checks["L_cell_mm"].setChecked(True)
    cfg_w.var_checks["t_wall_mm"].setChecked(True)
    cfg_w.objective_mode.set_value("min_volume")
    assert cfg_w.method.currentData() == "qlognei"
    cfg_w._cond_rows[0].fields["Q_min_W"].setText("50000")
    with pytest.raises(ValueError, match="min_volume"):
        cfg_w.build_study_arguments(page.capture_case())

    # min_mass with editable density 8000 kg/m3 passes schema validation.
    cfg_w.objective_mode.set_value("min_mass")
    cfg_w.solid_density.setValue(8000.0)
    args = cfg_w.build_study_arguments(page.capture_case())
    assert args["parametric_requirements"]["solid_density_kg_m3"] == pytest.approx(8000.0)
    assert args["allow_nu_re_extrapolation"] is False
    assert 1 <= args["fine_check"]["k_fine"] <= 3
    assert 0 <= args["fine_check"]["max_extra_after_flips"] <= 2

    # 1-4 conditions cap and air P >= 10 MPa rejection.
    cfg_w.add_condition_row()
    cfg_w.add_condition_row()
    cfg_w.add_condition_row()
    assert len(cfg_w._cond_rows) == 4
    assert not cfg_w.add_cond_btn.isEnabled()
    bad_json = tmp_path / "bad_air.json"
    bad_json.write_text(json.dumps({
        "conditions": [{
            "condition_id": "overP", "T_in_A_K": 420.0, "P_in_A_Pa": float(air_max_pressure_pa()),
            "mass_flow_A_kg_s": 0.02, "T_in_B_K": 300.0, "P_in_B_Pa": 101325.0, "mass_flow_B_kg_s": 0.08,
        }]
    }), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(bad_json), ""))
    cfg_w.import_conditions_json()
    assert len(cfg_w._cond_rows) == 4
    assert "工况导入失败" in page.status.text()


def test_live_update_handles_fine_check_stage_and_usable_fraction(window):
    page = window.optimization
    rep = _parametric_report(status="running", stage="fine_check")
    update = {
        "report": rep,
        "n_usable": 1,
        "n_failed": 0,
        "n_pareto": 1,
        "elapsed_s": 90.0,
        "eta_s": 120.0,
        "conditions_total": 2,
        "conditions_visible": [{"condition_id": "C1", "status": "running", "stage": "solve"}],
        "reasons": [],
    }
    page.show_live_update(update)
    assert "细网终验" in page.status.text()
    assert page.status_badge_spec()[1] == "细网终验中…"
    assert page.kpi_dp_caption.text() == "可用率"
    assert "1/1 (100.0%)" in page.kpi_dp.text()
    assert "Layer 1 预筛排除率：25.0%" in page.live_details.text()
    assert "Layer 2 失败模型" in page.live_details.text()


@pytest.mark.parametrize(
    ("mode", "n_cond", "has_q", "agg", "exp_plot_mode", "exp_y_sub", "exp_x_sub"),
    [
        ("pareto_q_dp", 1, True, "worst_ratio", "parametric_pareto", "换热量 Q [W]（达标比 Q/Q_min）", "最紧压降限值占用比 R"),
        ("pareto_q_dp", 1, False, "worst_ratio", "parametric_pareto", "换热量 Q [W]", "最紧压降限值占用比 R"),
        ("pareto_q_dp", 2, True, "worst_ratio", "parametric_pareto", "最坏工况换热达标比 Q/Q_min [1]", "最紧压降限值占用比 R"),
        ("pareto_q_dp", 2, True, "mean_ratio", "parametric_pareto", "多工况均值换热达标比 Q/Q_min [1]", "最紧压降限值占用比 R"),
        ("pareto_q_dp", 2, False, "worst_ratio", "parametric_pareto", "多工况平均换热量 Q [W]", "最紧压降限值占用比 R"),
        ("min_mass", 1, True, "worst_ratio", "parametric_mass", "芯体质量 m [kg]", "最大约束残差 [%]"),
        ("min_volume", 1, True, "worst_ratio", "parametric_volume", "外包体积 V [L]", "最大约束残差 [%]"),
    ],
)
def test_result_axes_single_vs_multi_condition_and_a1_a2_modes(
    window, mode, n_cond, has_q, agg, exp_plot_mode, exp_y_sub, exp_x_sub
):
    page = window.optimization
    rep = _parametric_report(objective_mode=mode, n_conditions=n_cond, has_q_min=has_q, heat_aggregation=agg)
    page.show_pareto(rep)
    assert page.pareto_view.mode == exp_plot_mode
    ax = page.pareto_view.figure.axes[0]
    assert exp_y_sub in ax.get_ylabel()
    assert exp_x_sub in ax.get_xlabel()
    assert not page.shows_result_pill()


def test_point_badges_bold_exploration_formal_pending_flipped(window):
    page = window.optimization
    base_row = _parametric_report()["history"][0]
    rows = []
    for idx, (st, r_val, u_val) in enumerate((
        ("passed_formal", 0.65, 1.18),
        ("passed_exploration", 0.72, 1.15),
        ("pending_fine_check", 0.80, 1.10),
        ("flipped", 0.75, 1.12),
    )):
        r = deepcopy(base_row)
        r["index"] = idx
        r["point_verification_status"] = st
        r["objectives"]["R"] = r_val
        r["objectives"]["U"] = u_val
        rows.append(r)
    rep = _parametric_report(
        history=rows,
        fine_checks={"3": {"point_verification_status": "flipped", "flip_reasons": ["dP_cold_Pa rel_diff=0.031 > 0.02"]}},
    )
    page.show_pareto(rep)

    page.select_design(1)
    assert page.parametric_status_badge.text() == "探索推荐"
    assert page.parametric_status_badge.font().weight() >= 700
    assert "font-weight: 800" in page.parametric_status_badge.styleSheet()

    page.select_design(0)
    assert page.parametric_status_badge.text() == "正式推荐"
    assert page.parametric_status_badge.font().weight() < 700

    page.select_design(2)
    assert page.parametric_status_badge.text() == "待核"

    page.select_design(3)
    assert page.parametric_status_badge.text() == "细网翻转"
    flip_rows = [r for r in page.selected_panel._data.spec_rows if r.label == "细网翻转原因"]
    assert flip_rows and "dP_cold_Pa" in flip_rows[0].value

    legend_texts = [t.get_text() for t in page.pareto_view.figure.axes[0].get_legend().get_texts()]
    assert any("正式推荐" in s for s in legend_texts)
    assert any("探索推荐" in s for s in legend_texts)
    assert any("待核" in s for s in legend_texts)
    assert any("细网翻转" in s for s in legend_texts)


def test_failed_points_have_no_invented_coordinates_and_show_kind(window):
    page = window.optimization
    assert set(FAILURE_KIND_LABELS_ZH) == set(_FAILURE_KINDS)

    # Case A: n_usable == 0 -> f09 failure card, zero plotted coordinates.
    failed_only = [
        {"index": 0, "phase": "initial", "status": "failed", "failure_kind": "choked_flow", "reason": "air outlet choked", "params": {"L_cell_mm": 4.2, "t_wall_mm": 0.55}},
        {"index": 1, "phase": "initial", "status": "failed", "failure_kind": "water_state", "reason": "near boiling", "params": {"L_cell_mm": 5.1, "t_wall_mm": 0.45}},
        {"index": 2, "phase": "initial", "status": "failed", "failure_kind": "not_converged", "reason": "max outer iter", "params": {"L_cell_mm": 5.5, "t_wall_mm": 0.50}},
    ]
    rep_all_fail = _parametric_report(
        status="failed", history=failed_only, recommendation_track="none",
        stop_reason="consecutive_non_analytic_failures",
    )
    page.show_pareto(rep_all_fail)
    assert not page.pareto_ready()
    assert len(page.pareto_view._points) == 0
    assert page._result_body_stack.currentWidget() is page._failed_card_host
    assert page._fail_card_title.text() == "未获得可用设计"
    assert "0/3 (0.0%)" in page._fail_cond_val.text()
    for word in ("窒息", "水相异常", "未收敛"):
        assert word in page._fail_reason_val.text()

    # Case B: partial failures -> only completed points plotted; failed rows live in drawer list.
    ok_row = _parametric_report()["history"][0]
    mixed = [ok_row, deepcopy(failed_only[0]), deepcopy(failed_only[1])]
    mixed[1]["index"] = 1
    mixed[2]["index"] = 2
    rep_partial = _parametric_report(history=mixed)
    page.show_pareto(rep_partial)
    assert [pt.index for pt in page.pareto_view._points] == [0]
    assert "可用率 1/3 (33.3%)" in page.pareto_view._title_note
    assert not page._failed_candidates_box.isHidden()
    assert len(page._failed_items) == 2
    first_btn = page._failed_list_layout.itemAt(0).widget()
    assert "窒息" in first_btn.text()
    first_btn.click()
    assert not page.failed_detail_label.isHidden()
    assert "L_cell=4.2 mm" in page.failed_detail_label.text()
    assert [pt.index for pt in page.pareto_view._points] == [0]


def test_display_reads_backend_accuracy_tolerances_and_custom_record_limits(window):
    page = window.optimization
    # Default record reads backend PER_SIDE_ACCURACY_STATEMENT and 1%/2% limits.
    rep_default = _parametric_report()
    page.show_pareto(rep_default)
    page.select_design(0)
    assert f"{FINE_METRIC_TOL * 100:g}%" in page.parametric_tolerance_label.text()
    assert f"{FINE_DP_METRIC_TOL * 100:g}%" in page.parametric_tolerance_label.text()
    spec_map = {r.label: r.value for r in page.selected_panel._data.spec_rows}
    assert PER_SIDE_ACCURACY_STATEMENT["air_side"]["note_zh"] in spec_map["精度说明"]
    assert PER_SIDE_ACCURACY_STATEMENT["water_side"]["note_zh"] in spec_map["精度说明"]

    # Custom record tolerances and statement appear verbatim (C3).
    custom_stmt = {
        "air_side": {"note_zh": "定制空气侧精度记录 3.21%"},
        "water_side": {"note_zh": "定制水侧精度记录 4.56%"},
        "core_and_transfer_scope": {"note_zh": "定制迁移说明"},
    }
    rep_custom = _parametric_report(
        fine_check_config={
            "enabled": True, "k_fine": 2, "max_extra_after_flips": 1, "max_fine_checks": 3,
            "fine_metric_tol": 0.005, "fine_dp_metric_tol": 0.015,
        },
        per_side_accuracy_statement=custom_stmt,
    )
    page.show_pareto(rep_custom)
    page.select_design(0)
    assert "0.5%" in page.parametric_tolerance_label.text()
    assert "1.5%" in page.parametric_tolerance_label.text()
    custom_spec = {r.label: r.value for r in page.selected_panel._data.spec_rows}
    assert "0.5%" in custom_spec["细网容差"] and "1.5%" in custom_spec["细网容差"]
    assert "定制空气侧精度记录 3.21%" in custom_spec["精度说明"]
    assert "定制水侧精度记录 4.56%" in custom_spec["精度说明"]


def test_pause_and_resume_parametric_study_without_reading_widgets(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    page = window.optimization
    source = tmp_path / "paused_param"
    source.mkdir()
    paused_rep = _parametric_report(status="paused", stage="evaluation")
    frozen_input = {
        "format": "optimization_parametric_v1",
        "method": "qlognehvi",
        "dimension": 3,
        "conditions": paused_rep["conditions"],
    }
    (source / "optimization-input.json").write_text(json.dumps(frozen_input), encoding="utf-8")
    (source / "optimization.json").write_text(json.dumps(paused_rep), encoding="utf-8")

    # C2 active-job guard + resume without touching current form widgets.
    job = controlled_job(window, monkeypatch)
    monkeypatch.setattr(page, "capture_case", lambda: pytest.fail("resume read current widgets"))
    monkeypatch.setattr(panel, "optimization_output_dir", lambda: tmp_path)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(source / "optimization.json"), ""))

    page.resume_button.click()
    assert job.route == "optimization.resume"
    assert Path(job.args["checkpoint_file"]) == source / "optimization.json"
    assert not page.start_button.isEnabled()
    assert not page.resume_button.isEnabled()
    assert not page.mode_selector.isEnabled()
    assert page.pause_button.isEnabled()
    assert page.cancel_button.isEnabled()
    assert page.has_active_job()
    assert page.has_active_job_for_dir(page.active_directory)

    # Pause action routes through WorkerLink.
    page.pause()
    assert (job.key, "pause") in job.actions

    # Fine-check active job hides pause while keeping cancel visible (C2 / pitfall 3).
    page._active_job_kind = "fine_check"
    assert not page.can_pause_active_job()
    window.workbench.switch_tab("pareto")
    refresh_header_status(window)
    assert page.pause_button.isHidden()
    assert not page.cancel_button.isHidden()

    # Complete the resumed parametric job and verify idle restoration.
    resumed_dir = Path(job.args["output_dir"])
    resumed_dir.mkdir(parents=True, exist_ok=True)
    final_rep = _parametric_report(status="completed", stage="finished")
    final_path = resumed_dir / "optimization.json"
    final_path.write_text(json.dumps(final_rep), encoding="utf-8")
    monkeypatch.setattr(panel, "read_record", lambda _p: {"body": final_rep})
    window.worker_link.job_event.emit(
        job.key,
        {"job_id": job.key, "type": "state", "data": {"state": "completed", "error": None, "outputs": {"report": str(final_path)}}},
    )
    _wait_for(page.is_idle)
    assert page.start_button.isEnabled()
    assert page.resume_button.isEnabled()
    assert page.mode_selector.isEnabled()
    assert not page.has_active_job()
    assert page.pareto_view.mode == "parametric_pareto"
