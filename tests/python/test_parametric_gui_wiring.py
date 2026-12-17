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
    cfg_w = page.parametric_config
    cfg_w.objective_mode.set_value("pareto_q_dp")
    cfg_w.envelope_mode.set_value("fixed")
    cfg_w.port_template.setCurrentIndex(cfg_w.port_template.findData("full_open"))
    cfg_w.arrangement.setCurrentIndex(cfg_w.arrangement.findData("cross"))
    cfg_w.solid_density.setValue(float(DEFAULT_SOLID_DENSITY_KG_M3))
    cfg_w.material_label.setText("304 不锈钢")
    cfg_w.m_max_edit.setText("")
    cfg_w.v_max_edit.setText("")
    for key, (lo_sp, hi_sp) in cfg_w.var_bounds.items():
        _, _, l_lo, l_hi, d_lo, d_hi, _, _ = cfg_w._var_specs[key]
        lo_sp.setRange(l_lo, l_hi)
        hi_sp.setRange(l_lo, l_hi)
        lo_sp.setValue(d_lo)
        hi_sp.setValue(d_hi)
        if cfg_w.var_checks[key].isEnabled():
            cfg_w.var_checks[key].setChecked(key in ("L_cell_mm", "t_wall_mm"))
    cfg_w._seed_initial_row()
    cfg_w.clear_quick_seed()
    cfg_w._sync_ui()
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

    page.parametric_config._cond_rows[0].fields["dP_A_max_Pa"].setText("25000")
    page.parametric_config._cond_rows[0].fields["dP_B_max_Pa"].setText("15000")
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
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("25000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("15000")
    cfg_w.objective_mode.set_value("min_volume")
    assert cfg_w.method.currentData() == "qlognei"
    cfg_w._cond_rows[0].fields["Q_min_W"].setText("50000")
    with pytest.raises(ValueError, match="最小体积"):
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
    assert "第 1 层 解析预筛排除率：25.0%" in page.live_details.text()
    assert "第 2 层 失败模型（高斯过程失败模型）" in page.live_details.text()


@pytest.mark.parametrize(
    ("mode", "n_cond", "has_q", "agg", "exp_plot_mode", "exp_y_sub", "exp_x_sub"),
    [
        ("pareto_q_dp", 1, True, "worst_ratio", "parametric_pareto", "换热量 Q [W]（达标比 Q/Q_min）", "最紧压降限值占用比 R"),
        ("pareto_q_dp", 1, False, "worst_ratio", "parametric_pareto", "换热量 Q [W]", "最紧压降限值占用比 R"),
        ("pareto_q_dp", 2, True, "worst_ratio", "parametric_pareto", "最坏工况换热达标比 Q/Q_min [1]", "最紧压降限值占用比 R"),
        ("pareto_q_dp", 2, True, "mean_ratio", "parametric_pareto", "多工况均值换热达标比 Q/Q_min [1]", "最紧压降限值占用比 R"),
        ("pareto_q_dp", 2, False, "worst_ratio", "parametric_pareto", "多工况平均换热量 Q [W]", "最紧压降限值占用比 R"),
        ("min_mass", 1, True, "worst_ratio", "parametric_mass", "芯体质量 m [kg]", "最大约束违反量 [%]"),
        ("min_volume", 1, True, "worst_ratio", "parametric_volume", "外包体积 V [L]", "最大约束违反量 [%]"),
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
    # Exploration recommendation track -> bold 探索推荐 badge & triangle marker.
    rep_expl = _apply_backend_rec_record(rows_spec=[
        {"index": 0, "exploration_eligible": True, "fine_status": "passed_exploration", "coarse_R": 0.72, "coarse_U": 1.15, "fine_R": 0.72, "fine_U": 1.15},
        {"index": 1, "exploration_eligible": True, "fine_status": "flipped", "flip_reasons": ["dP_cold_Pa rel_diff=0.031 > 0.02"], "coarse_R": 0.75, "coarse_U": 1.12},
    ])
    page.show_pareto(rep_expl)
    page.select_design(0)
    assert page.parametric_status_badge.text() == "探索推荐"
    assert page.parametric_status_badge.font().weight() >= 700
    assert "font-weight: 800" in page.parametric_status_badge.styleSheet()
    page.select_design(1)
    assert page.parametric_status_badge.text() == "细网翻转"
    assert "dP_cold_Pa" in _all_widget_text(page._parametric_details_host)
    legend_expl = [t.get_text() for t in page.pareto_view.figure.axes[0].get_legend().get_texts()]
    assert any("探索推荐" in s for s in legend_expl)
    assert any("细网翻转" in s for s in legend_expl)

    # Formal recommendation track -> 正式推荐 (not bold) + 待核.
    rep_formal = _apply_backend_rec_record(rows_spec=[
        {"index": 0, "formal_eligible": True, "fine_status": "passed_formal", "coarse_R": 0.65, "coarse_U": 1.18, "fine_R": 0.65, "fine_U": 1.18},
        {"index": 1, "formal_eligible": True, "coarse_R": 0.80, "coarse_U": 1.10},
    ])
    page.show_pareto(rep_formal)
    page.select_design(0)
    assert page.parametric_status_badge.text() == "正式推荐"
    assert page.parametric_status_badge.font().weight() < 700
    page.select_design(1)
    assert page.parametric_status_badge.text() == "待核"
    legend_f = [t.get_text() for t in page.pareto_view.figure.axes[0].get_legend().get_texts()]
    assert any("正式推荐" in s for s in legend_f)
    assert any("待核" in s for s in legend_f)


def test_failed_points_have_no_invented_coordinates_and_show_kind(window):
    from tm1.applications.optimization.parametric_fine_check import DEFAULT_CONSECUTIVE_FAILURE_STOP

    page = window.optimization
    assert set(FAILURE_KIND_LABELS_ZH) == set(_FAILURE_KINDS)

    # Case A: n_usable == 0 -> f09 failure card with backend-consistent 5 failed rows, zero plotted coordinates.
    kinds = ("choked_flow", "water_state", "not_converged", "applicability", "preparation")
    failed_only = [
        {"index": i, "phase": "initial", "status": "failed", "failure_kind": kinds[i % len(kinds)], "reason": f"fail {i}", "params": {"L_cell_mm": 4.2 + 0.2 * i, "t_wall_mm": 0.55}}
        for i in range(DEFAULT_CONSECUTIVE_FAILURE_STOP)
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
    assert f"0/{DEFAULT_CONSECUTIVE_FAILURE_STOP} (0.0%)" in page._fail_cond_val.text()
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
    assert "4.2 mm" in page.failed_detail_label.text()
    assert [pt.index for pt in page.pareto_view._points] == [0]


def test_display_reads_backend_accuracy_tolerances_and_custom_record_limits(window):
    page = window.optimization
    # Default record reads backend PER_SIDE_ACCURACY_STATEMENT and 1%/2% limits.
    rep_default = _parametric_report()
    page.show_pareto(rep_default)
    page.select_design(0)
    assert f"{FINE_METRIC_TOL * 100:g}%" in page.parametric_tolerance_label.text()
    assert f"{FINE_DP_METRIC_TOL * 100:g}%" in page.parametric_tolerance_label.text()
    det_txt = _all_widget_text(page._parametric_details_host)
    assert PER_SIDE_ACCURACY_STATEMENT["air_side"]["note_zh"] in det_txt
    assert PER_SIDE_ACCURACY_STATEMENT["water_side"]["note_zh"] in det_txt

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
    custom_det = _all_widget_text(page._parametric_details_host)
    assert "定制空气侧精度记录 3.21%" in custom_det
    assert "定制水侧精度记录 4.56%" in custom_det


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


def _apply_backend_rec_record(
    *,
    objective_mode: str = "pareto_q_dp",
    n_conditions: int = 2,
    has_q_min: bool = True,
    heat_aggregation: str = "worst_ratio",
    rows_spec: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a consistent synthetic parametric record finalized by real apply_parametric_recommendations."""
    from tm1.applications.optimization.parametric_fine_check import apply_parametric_recommendations

    conds = []
    req_conds: dict[str, dict[str, Any]] = {}
    for i in range(1, n_conditions + 1):
        cid = f"C{i}"
        conds.append({
            "condition_id": cid, "config": {},
            "mass_flow_A_kg_s": 0.02276073333333333 * i, "mass_flow_B_kg_s": 0.0864722781 * i,
        })
        lim: dict[str, Any] = {"dP_A_max_Pa": 25000.0, "dP_B_max_Pa": 15000.0}
        if has_q_min:
            lim["Q_min_W"] = 60000.0
        req_conds[cid] = lim

    history: list[dict[str, Any]] = []
    fine_checks: dict[str, Any] = {}
    for spec in rows_spec:
        idx = int(spec["index"])
        coarse_q = float(spec.get("coarse_Q_W", 69000.0))
        coarse_dpa = float(spec.get("coarse_dP_A_Pa", 21250.0))
        coarse_dpb = float(spec.get("coarse_dP_B_Pa", 9000.0))
        coarse_res = float(spec.get("coarse_max_residual", -0.15))
        coarse_viol = float(spec.get("coarse_max_violation", max(0.0, coarse_res)))
        coarse_feas = bool(spec.get("feasible", coarse_viol <= 0.0))
        coarse_checks = {
            c["condition_id"]: {
                "Q_W": coarse_q, "Q_hot_W": coarse_q + 120.0,
                "dP_A_Pa": coarse_dpa, "dP_B_Pa": coarse_dpb,
                "max_residual": coarse_res, "feasible": coarse_feas,
            }
            for c in conds
        }
        coarse_obj = {
            "objective_mode": objective_mode,
            "U": float(spec.get("coarse_U", 1.15 if has_q_min else coarse_q)),
            "R": float(spec.get("coarse_R", coarse_dpa / 25000.0)),
            "heat_objective_unit": "1" if has_q_min else "W",
            "heat_aggregation": heat_aggregation if has_q_min else "mean_W",
            "governing_heat_condition": "C1", "governing_dp_condition": "C1", "governing_dp_side": "A",
            "core_mass_kg": float(spec.get("coarse_mass_kg", 15.04)),
            "envelope_volume_m3": float(spec.get("coarse_vol_m3", 0.0625)),
            "feasible": coarse_feas, "max_violation": coarse_viol,
        }
        row = {
            "index": idx, "phase": "initial", "status": "completed",
            "params": spec.get("params") or {"L_cell_mm": 6.12, "t_wall_mm": 0.42},
            "objectives": coarse_obj, "constraint_checks": coarse_checks, "feasible": coarse_feas,
            "coarse_formal_eligible": bool(spec.get("formal_eligible", False)),
            "coarse_exploration_eligible": bool(spec.get("exploration_eligible", False)),
        }
        history.append(row)
        if "fine_status" in spec:
            f_st = spec["fine_status"]
            f_q = float(spec.get("fine_Q_W", 68520.0))
            f_dpa = float(spec.get("fine_dP_A_Pa", 21550.0))
            f_dpb = float(spec.get("fine_dP_B_Pa", 9000.0))
            f_res = float(spec.get("fine_max_residual", -0.138))
            f_viol = float(spec.get("fine_max_violation", max(0.0, f_res)))
            f_obj = {
                **coarse_obj,
                "U": float(spec.get("fine_U", 1.142 if has_q_min else f_q)),
                "R": float(spec.get("fine_R", f_dpa / 25000.0)),
                "core_mass_kg": float(spec.get("fine_mass_kg", coarse_obj["core_mass_kg"])),
                "envelope_volume_m3": float(spec.get("fine_vol_m3", coarse_obj["envelope_volume_m3"])),
                "feasible": f_viol <= 0.0, "max_violation": f_viol,
            }
            f_checks = {
                c["condition_id"]: {
                    "Q_W": f_q, "Q_hot_W": f_q + 100.0,
                    "dP_A_Pa": f_dpa, "dP_B_Pa": f_dpb,
                    "max_residual": f_res, "feasible": f_viol <= 0.0,
                }
                for c in conds
            }
            is_formal = f_st == "passed_formal"
            is_expl = f_st == "passed_exploration"
            fine_checks[str(idx)] = {
                "trigger": "automatic",
                "point_verification_status": f_st,
                "flip_reasons": list(spec.get("flip_reasons") or ()),
                "fine_summary": {
                    "formal_eligible": is_formal,
                    "exploration_eligible": is_expl,
                    "transfer_flags": [], "extrapolation_flags": [],
                    "exceptions_used": ["low_re_corners"] if is_expl else [],
                    "unapproved_rejects": [],
                },
                "fine_objectives": f_obj,
                "fine_constraint_checks": f_checks,
            }

    rec = _parametric_report(
        objective_mode=objective_mode, n_conditions=n_conditions, has_q_min=has_q_min,
        heat_aggregation=heat_aggregation, history=history, fine_checks=fine_checks,
    )
    apply_parametric_recommendations(rec)
    return rec


def _all_widget_text(root) -> str:
    from PySide6.QtWidgets import QLabel, QPushButton
    parts = [w.text().replace("\u200b", "") for w in root.findChildren(QLabel) if not w.isHidden()]
    parts.extend(w.text().replace("\u200b", "") for w in root.findChildren(QPushButton) if not w.isHidden())
    return "\n".join(parts)


def test_r2_h1_recommendations_follow_backend_indices_and_track(window):
    page = window.optimization
    # Negative 1: exploration passed, formal pending -> blocked (recommended_indices == []).
    blocked = _apply_backend_rec_record(rows_spec=[
        {"index": 0, "exploration_eligible": True, "fine_status": "passed_exploration", "coarse_U": 1.15, "coarse_R": 0.85, "fine_U": 1.142, "fine_R": 0.862},
        {"index": 1, "formal_eligible": True, "coarse_U": 1.128, "coarse_R": 0.81},
    ])
    assert blocked["recommendation_track"] == "not_final_checked"
    assert blocked["recommended_indices"] == []
    page.show_pareto(blocked)
    legend = [t.get_text() for t in page.pareto_view.figure.axes[0].get_legend().get_texts()]
    assert not any("探索推荐" in s for s in legend)
    assert any("粗网前沿" in s for s in legend)
    page.select_design(0)
    assert "探索推荐" not in page.parametric_status_badge.text()
    assert page.parametric_status_badge.font().weight() < 700

    # Negative 2: two formal-passed min_mass points, #1 dominated -> only [0] recommended.
    dom = _apply_backend_rec_record(objective_mode="min_mass", rows_spec=[
        {"index": 0, "formal_eligible": True, "fine_status": "passed_formal", "coarse_mass_kg": 15.04, "fine_mass_kg": 15.04},
        {"index": 1, "formal_eligible": True, "fine_status": "passed_formal", "coarse_mass_kg": 15.18, "fine_mass_kg": 15.18},
        {"index": 2, "formal_eligible": True, "coarse_mass_kg": 15.28},
    ])
    assert dom["recommendation_track"] == "formal"
    assert dom["recommended_indices"] == [0]
    page.show_pareto(dom)
    legend_dom = [t.get_text() for t in page.pareto_view.figure.axes[0].get_legend().get_texts()]
    assert "正式推荐 (1)" in legend_dom
    page.select_design(1)
    assert "正式推荐" not in page.parametric_status_badge.text()


def test_r2_h2_same_grid_conditions_and_max_violation_x_axis(window):
    page = window.optimization
    # Pareto: #0 passed fine check -> both objectives and condition C1 must come from fine grid.
    rep = _apply_backend_rec_record(rows_spec=[
        {"index": 0, "exploration_eligible": True, "fine_status": "passed_exploration",
         "coarse_Q_W": 69000.0, "coarse_dP_A_Pa": 21250.0, "coarse_U": 1.15, "coarse_R": 0.85,
         "fine_Q_W": 68520.0, "fine_dP_A_Pa": 21550.0, "fine_U": 1.142, "fine_R": 0.862},
    ])
    page.show_pareto(rep)
    page.select_design(0)
    drawer_txt = _all_widget_text(page._selected_drawer_body)
    assert "68520" in drawer_txt and "21550" in drawer_txt
    assert "69000" not in drawer_txt and "21250" not in drawer_txt

    # min_mass / min_volume: x-axis must use same-grid 100 * max_violation (0.0% feasible, 8.5% infeasible).
    for mode in ("min_mass", "min_volume"):
        rep_m = _apply_backend_rec_record(objective_mode=mode, rows_spec=[
            {"index": 0, "formal_eligible": True, "fine_status": "passed_formal",
             "coarse_max_residual": -0.15, "coarse_max_violation": 0.0,
             "fine_max_residual": -0.138, "fine_max_violation": 0.0},
            {"index": 1, "feasible": False, "coarse_max_residual": 0.085, "coarse_max_violation": 0.085, "coarse_mass_kg": 14.5},
        ])
        page.show_pareto(rep_m)
        xs = {pt.index: pt.x for pt in page.pareto_view._points}
        assert xs[0] == pytest.approx(0.0)
        assert xs[1] == pytest.approx(8.5)


def test_r2_h3_worst_ratio_never_shows_mean_or_equal_share(window):
    page = window.optimization
    rep_w = _apply_backend_rec_record(n_conditions=2, has_q_min=True, heat_aggregation="worst_ratio", rows_spec=[
        {"index": 0, "formal_eligible": True, "fine_status": "passed_formal"},
    ])
    page.show_pareto(rep_w)
    page.select_design(0)
    txt_w = _all_widget_text(page._selected_drawer_body)
    assert "最弱工况" in txt_w
    assert "各占 1/2" not in txt_w
    assert "2 工况均值" not in txt_w

    rep_m = _apply_backend_rec_record(n_conditions=2, has_q_min=True, heat_aggregation="mean_ratio", rows_spec=[
        {"index": 0, "formal_eligible": True, "fine_status": "passed_formal"},
    ])
    page.show_pareto(rep_m)
    page.select_design(0)
    txt_m = _all_widget_text(page._selected_drawer_body)
    assert "均值" in txt_m and "各占 1/2" in txt_m


def test_r2_h4_velocity_inlet_uses_backend_conversion_and_blocks_blank(window):
    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config

    # Mass-flow normal path preserves exact Shanghai flows; blank mass flow refuses copy & blocks submit.
    cfg_w.use_current_condition()
    assert cfg_w._cond_rows[0].to_raw_dict()["mass_flow_A_kg_s"] == "0.02276073333333333"
    before_blank = cfg_w._cond_rows[0].to_raw_dict(include_signature=True)
    window.le_mass_flowA.setText("")
    cfg_w.use_current_condition()
    assert cfg_w._cond_rows[0].to_raw_dict(include_signature=True) == before_blank
    with pytest.raises(ValueError):
        cfg_w.build_study_arguments(page.capture_case())
    window.case_files.load_named_preset("Shanghai (3D Gyroid)")

    # Side A velocity inlet: in-window 6 vs 12 m/s converts via backend condition_inputs (2x scaling).
    window.combo_inlet_modeA.setCurrentIndex(0)
    window.le_uA.setText("6")
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("25000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("15000")
    m_a_6 = cfg_w.build_study_arguments(page.capture_case())["conditions"][0]["mass_flow_A_kg_s"]

    window.le_uA.setText("12")
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("25000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("15000")
    m_a_12 = cfg_w.build_study_arguments(page.capture_case())["conditions"][0]["mass_flow_A_kg_s"]
    assert m_a_6 != pytest.approx(0.02276073333333333)
    assert m_a_12 == pytest.approx(2.0 * m_a_6, rel=1e-6)

    # Side B velocity inlet: 0.05 vs 0.10 m/s converts via backend condition_inputs (2x scaling).
    window.combo_inlet_modeA.setCurrentIndex(1)
    window.combo_inlet_modeB.setCurrentIndex(0)
    window.le_uB.setText("0.05")
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("25000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("15000")
    m_b_1 = cfg_w.build_study_arguments(page.capture_case())["conditions"][0]["mass_flow_B_kg_s"]
    window.le_uB.setText("0.10")
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("25000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("15000")
    m_b_2 = cfg_w.build_study_arguments(page.capture_case())["conditions"][0]["mass_flow_B_kg_s"]
    assert m_b_2 == pytest.approx(2.0 * m_b_1, rel=1e-6)

    # Out-of-window velocity (2 m/s in experimental mode) and blank velocity refuse copy, keep old row, & block submit.
    window.combo_inlet_modeB.setCurrentIndex(1)
    window.combo_inlet_modeA.setCurrentIndex(0)
    before_bad_u = cfg_w._cond_rows[0].to_raw_dict(include_signature=True)
    for bad_u in ("2", ""):
        window.le_uA.setText(bad_u)
        cfg_w.use_current_condition()
        assert cfg_w._cond_rows[0].to_raw_dict(include_signature=True) == before_bad_u
        with pytest.raises(ValueError):
            cfg_w.build_study_arguments(page.capture_case())


def test_r2_h5_x1_import_rejects_bad_limits_and_has_no_default_dp(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config

    # X1: fresh / use_current row has empty dP limits and blocks submit.
    cfg_w.use_current_condition()
    raw0 = cfg_w._cond_rows[0].to_raw_dict()
    assert raw0["dP_A_max_Pa"] == "" and raw0["dP_B_max_Pa"] == ""
    with pytest.raises(ValueError):
        cfg_w.build_study_arguments(page.capture_case())

    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")

    # Wrong condition IDs in parametric_requirements must fail and preserve existing rows.
    wrong = tmp_path / "wrong-ids.json"
    wrong.write_text(json.dumps({
        "conditions": [{"condition_id": "C1", "T_in_A_K": 420.0, "P_in_A_Pa": 190000.0, "mass_flow_A_kg_s": 0.02, "T_in_B_K": 300.0, "P_in_B_Pa": 101325.0, "mass_flow_B_kg_s": 0.08}],
        "parametric_requirements": {"conditions": {"C2": {"dP_A_max_Pa": 10000.0, "dP_B_max_Pa": 9000.0, "Q_min_W": 50000.0}}},
    }), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(wrong), ""))
    cfg_w.import_conditions_json()
    assert "工况导入失败" in page.status.text()
    assert cfg_w._cond_rows[0].to_raw_dict()["dP_A_max_Pa"] == "18000"

    # Non-mapping parametric_requirements (list) must not raise uncaught AttributeError.
    bad_list = tmp_path / "list-req.json"
    bad_list.write_text(json.dumps({
        "conditions": [{"condition_id": "C1", "T_in_A_K": 420.0, "P_in_A_Pa": 190000.0, "mass_flow_A_kg_s": 0.02, "T_in_B_K": 300.0, "P_in_B_Pa": 101325.0, "mass_flow_B_kg_s": 0.08}],
        "parametric_requirements": ["not-a-dict"],
    }), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(bad_list), ""))
    cfg_w.import_conditions_json()
    assert "工况导入失败" in page.status.text()
    assert cfg_w._cond_rows[0].to_raw_dict()["dP_A_max_Pa"] == "18000"

    # Conditions-only JSON imports with empty dP limits (X1).
    cond_only = tmp_path / "cond-only.json"
    cond_only.write_text(json.dumps({
        "conditions": [{"condition_id": "C_only", "T_in_A_K": 420.0, "P_in_A_Pa": 190000.0, "mass_flow_A_kg_s": 0.02, "T_in_B_K": 300.0, "P_in_B_Pa": 101325.0, "mass_flow_B_kg_s": 0.08}],
    }), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(cond_only), ""))
    cfg_w.import_conditions_json()
    imported = cfg_w._cond_rows[0].to_raw_dict()
    assert imported["condition_id"] == "C_only"
    assert imported["dP_A_max_Pa"] == "" and imported["dP_B_max_Pa"] == ""


def test_r2_h6_full_nested_draft_validation_and_roundtrips(window):
    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config
    cfg_w.use_current_condition()
    orig_t = window.le_TinA.text()

    # Bad preset with conditions=[None] and altered TinA=511 must fail BEFORE mutating any widget.
    preset = window.case_files.capture_current_preset("bad-nested")
    bad = deepcopy(preset)
    bad["line_edits"]["le_TinA"] = "511"
    bad["optimization_parametric"]["conditions"] = [None]
    with pytest.raises(ValueError):
        window.case_files.validate_preset(bad, complete=True)
    with pytest.raises(ValueError):
        window.case_files.apply_user_preset(bad, show_notice=False)
    assert window.le_TinA.text() == orig_t
    assert len(cfg_w._cond_rows) == 1

    # Round-trip 1: empty active_variables=[] stays empty.
    for chk in cfg_w.var_checks.values():
        chk.setChecked(False)
    assert cfg_w.active_variables() == []
    st_empty = cfg_w.capture_state()
    cfg_w.var_checks["L_cell_mm"].setChecked(True)
    cfg_w.restore_state(st_empty)
    assert cfg_w.active_variables() == []

    # Round-trip 2: snapshot case_signature survives save/restore and blocks stale Case changes without auto-follow.
    cfg_w.var_checks["L_cell_mm"].setChecked(True)
    cfg_w.var_checks["t_wall_mm"].setChecked(True)
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("25000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("15000")
    st_seed = cfg_w.capture_state()
    assert st_seed["conditions"][0].get("case_signature") is not None
    cfg_w.restore_state(st_seed)
    assert cfg_w._cond_rows[0].case_signature == st_seed["conditions"][0]["case_signature"]
    window.le_TinA.setText("462")
    page.refresh_setup()
    assert cfg_w._cond_rows[0].to_raw_dict()["T_in_A_K"] != "462"
    with pytest.raises(ValueError, match="公共工况已改，请点“使用当前”更新工况行"):
        cfg_w.build_study_arguments(page.capture_case())


def test_r2_h7_rejects_invalid_design_space_and_reads_backend_domain(window):
    from tm1.model_configs.model_parameters import load_preparation_df_parameters

    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("25000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("15000")

    df_dom = load_preparation_df_parameters()["domain"]
    assert cfg_w.var_bounds["L_cell_mm"][0].minimum() == pytest.approx(float(df_dom["L_nodes_mm"][0]))
    assert cfg_w.var_bounds["L_cell_mm"][1].maximum() == pytest.approx(float(df_dom["L_nodes_mm"][-1]))
    assert cfg_w.var_bounds["t_wall_mm"][0].minimum() == pytest.approx(float(df_dom["t_nodes_mm"][0]))
    assert cfg_w.var_bounds["t_wall_mm"][1].maximum() == pytest.approx(float(df_dom["t_nodes_mm"][-1]))

    # shanghai_staggered + counter rejected before submission.
    cfg_w.port_template.setCurrentIndex(cfg_w.port_template.findData("shanghai_staggered"))
    assert cfg_w.arrangement.currentData() == "cross"
    cfg_w.arrangement.setEnabled(True)
    cfg_w.arrangement.setCurrentIndex(cfg_w.arrangement.findData("counter"))
    with pytest.raises(ValueError, match="端口模板|流动布置|搜索空间"):
        cfg_w.build_study_arguments(page.capture_case())

    # Out-of-domain L_cell_mm=[5, 20] rejected before submission.
    cfg_w.port_template.setCurrentIndex(cfg_w.port_template.findData("full_open"))
    cfg_w.var_bounds["L_cell_mm"][1].setMaximum(50.0)
    cfg_w.var_bounds["L_cell_mm"][0].setValue(5.0)
    cfg_w.var_bounds["L_cell_mm"][1].setValue(20.0)
    with pytest.raises(ValueError, match="胞元|标定域|搜索空间"):
        cfg_w.build_study_arguments(page.capture_case())


def test_r2_h8_command_palette_d1_command_always_runs_d1(window, tmp_path, monkeypatch):
    from tm1.applications.gui.ui.command_palette import build_actions

    page = window.optimization
    page.set_optimization_mode("parametric")
    job = controlled_job(window, monkeypatch)
    monkeypatch.setattr(panel, "optimization_output_dir", lambda: tmp_path)

    cmd = next(a for a in build_actions(window) if a.title == "开始连续场优化")
    cmd.callback()
    assert job.route == "optimization.study"
    assert job.args.get("format") != "optimization_parametric_v1"
    assert not page.is_parametric_mode()
    page._study_key = None
    page._launching = False
    page._set_busy(False)


def test_r2_m1_completed_fine_check_stage_and_non_composite_extrema(window, tmp_path, monkeypatch):
    from tm1.applications.gui.ui.parametric_opt_state import parametric_live_summary

    page = window.optimization
    page.set_optimization_mode("parametric")
    controlled_job(window, monkeypatch)
    monkeypatch.setattr(panel, "optimization_output_dir", lambda: tmp_path)
    page.parametric_config._cond_rows[0].fields["dP_A_max_Pa"].setText("25000")
    page.parametric_config._cond_rows[0].fields["dP_B_max_Pa"].setText("15000")
    page.start()

    # Exact backend sequence: status="completed" with stage="fine_check" while job still runs.
    rep_fc = _parametric_report(status="completed", stage="fine_check")
    page.show_live_update({
        "report": rep_fc, "n_usable": 1, "n_failed": 0, "n_pareto": 1,
        "elapsed_s": 60.0, "eta_s": 0.0, "conditions_total": 1, "conditions_visible": [], "reasons": [],
    })
    assert "细网终验" in page.status.text() and page.status.text() != "完成"
    assert page.status_badge_spec() == ("run", "细网终验中…")
    assert "0.0 min" not in page.kpi_eta.text()
    assert "含均匀基准" not in page.spark_caption.text()
    page._study_key = None
    page._launching = False
    page._set_busy(False)

    # Distinct extrema must be labeled separately (最低 R / 最高 U).
    r0 = _parametric_report()["history"][0]
    r1 = deepcopy(r0)
    r0["objectives"]["R"], r0["objectives"]["U"] = 0.850, 1.150
    r1["index"], r1["objectives"]["R"], r1["objectives"]["U"] = 1, 0.810, 1.128
    live = parametric_live_summary(_parametric_report(history=[r0, r1]))
    assert "最低 R=0.810" in live["best_value"] and "最高 U=1.150" in live["best_value"]


def test_r2_m2_zero_usable_paused_and_cancelled_not_rendered_as_failed(window):
    page = window.optimization
    for st, exp_short in (("paused", "已暂停"), ("cancelled", "已取消")):
        rep = _parametric_report(status=st, stage="initial", history=[], recommendation_track="not_final_checked")
        page.show_pareto(rep)
        assert page.status_badge_spec() == ("warn", exp_short)
        assert "失败" not in page._fail_card_title.text()
        assert exp_short in page._fail_card_title.text()


def test_r2_7a_7b_7c_7d_7e_ui_labels_layout_failed_card_and_chinese(window):
    from PySide6.QtWidgets import QApplication, QLabel, QScrollArea
    from tm1.applications.optimization.parametric_fine_check import DEFAULT_CONSECUTIVE_FAILURE_STOP
    from tm1.applications.optimization.parametric_optimizer import DEFAULT_BO_FAILURE_MODEL, SOBOL_FAILURE_MODEL

    page = window.optimization
    window.resize(1280, 720)
    window.show()
    window.workbench.switch_tab("pareto")
    page.set_optimization_mode("parametric")
    QApplication.processEvents()

    # 7a + 7e: persistent labels/units, concise formatted display with exact underlying float, Chinese default material.
    cfg_w = page.parametric_config
    cfg_w.use_current_condition()
    row0 = cfg_w._cond_rows[0]
    row_labels = "\n".join(lb.text() for lb in row0.findChildren(QLabel))
    assert "流量" in row_labels and "kg/s" in row_labels and "入口温度" in row_labels
    assert len(row0.fields["mass_flow_A_kg_s"].text()) < len("0.02276073333333333")
    assert row0.to_raw_dict()["mass_flow_A_kg_s"] == "0.02276073333333333"
    assert cfg_w.material_label.text() == "304 不锈钢"
    cfg_labels = "\n".join(lb.text() for lb in cfg_w.findChildren(QLabel))
    assert "下界" in cfg_labels and "上界" in cfg_labels and "质量上限" in cfg_labels and "体积上限" in cfg_labels

    # 7b: ready card has no vertical clipping at 1280x720.
    need_h = page._ready_desc.heightForWidth(page._ready_desc.width())
    assert page._ready_desc.height() >= need_h

    # 7c: 8-variable selected drawer does not overflow 1280x720 viewport and keeps label column readable.
    params_8 = {
        "L_dom_m": 1.0, "H_dom_m": 0.25, "Lz_m": 0.25, "L_cell_mm": 6.12,
        "t_wall_mm": 0.42, "w_frac": 0.22, "in_ctr_frac": 0.75, "out_ctr_frac": 0.25,
    }
    rep8 = _apply_backend_rec_record(rows_spec=[
        {"index": 0, "formal_eligible": True, "fine_status": "passed_formal", "params": params_8},
    ])
    page.show_pareto(rep8)
    page.select_design(0)
    window.inspector_drawer._on_tab_changed(1)
    QApplication.processEvents()
    scroll = page._selected_drawer_body.parentWidget()
    while scroll is not None and not isinstance(scroll, QScrollArea):
        scroll = scroll.parentWidget()
    assert scroll is not None
    assert page._selected_drawer_body.width() <= scroll.viewport().width() + 2

    # 7d: 5-row consecutive failure + insufficient_usable_initial_designs + row labels without duplication.
    failed_5 = [
        {"index": i, "phase": "initial", "status": "failed", "failure_kind": "choked_flow" if i < 3 else "water_state", "reason": "failed", "params": {"L_cell_mm": 5.0, "t_wall_mm": 0.4}}
        for i in range(DEFAULT_CONSECUTIVE_FAILURE_STOP)
    ]
    rep_f5 = _parametric_report(status="failed", history=failed_5, recommendation_track="none", stop_reason="consecutive_non_analytic_failures")
    page.show_pareto(rep_f5)
    assert tuple(lb.text() for lb in page._fail_row_labels) == ("可用率", "停止原因", "失败分类")
    assert page._fail_stage_val.text() not in page._fail_reason_val.text()

    rep_insuf = _parametric_report(
        status="failed", history=failed_5[:3], recommendation_track="none",
        stop_reason="insufficient_usable_initial_designs",
    )
    rep_insuf["reason"] = "BO requires at least two distinct usable initial designs"
    page.show_pareto(rep_insuf)
    assert "BO requires" not in page._fail_stage_val.text()
    assert "初始" in page._fail_stage_val.text()

    # 7e + X3/X4: 第 1 层 / 第 2 层 and exact backend failure-model constants.
    from tm1.applications.gui.ui.parametric_opt_state import parametric_live_summary
    live_bo = parametric_live_summary({**rep8, "failure_model_summary": {"model": DEFAULT_BO_FAILURE_MODEL, "active_iterations": 1, "fallback_iterations": 0}})
    joined_bo = "\n".join(live_bo["extra_lines"])
    assert "第 1 层 解析预筛排除率" in joined_bo and "第 2 层 失败模型（高斯过程失败模型）" in joined_bo
    assert "Layer 1" not in joined_bo and "Layer 2" not in joined_bo
    live_sobol = parametric_live_summary({**rep8, "failure_model_summary": {"model": SOBOL_FAILURE_MODEL, "active_iterations": 0, "fallback_iterations": 0}})
    assert "第 2 层 失败模型（未启用）" in "\n".join(live_sobol["extra_lines"])
    live_unk = parametric_live_summary({**rep8, "failure_model_summary": {"model": "future_model_v9", "active_iterations": 1, "fallback_iterations": 0}})
    assert "future_model_v9" in "\n".join(live_unk["extra_lines"])


def test_r3_h1_add_condition_row_clears_both_dp_limits(window):
    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")

    cfg_w.add_condition_row()
    assert len(cfg_w._cond_rows) == 2
    r2 = cfg_w._cond_rows[1].to_raw_dict()
    assert r2["dP_A_max_Pa"] == "" and r2["dP_B_max_Pa"] == ""
    with pytest.raises(ValueError):
        cfg_w.build_study_arguments(page.capture_case())

    cfg_w._cond_rows[1].fields["dP_A_max_Pa"].setText("21000")
    with pytest.raises(ValueError):
        cfg_w.build_study_arguments(page.capture_case())

    cfg_w._cond_rows[1].fields["dP_B_max_Pa"].setText("14000")
    args = cfg_w.build_study_arguments(page.capture_case())
    req_c = args["parametric_requirements"]["conditions"]
    assert req_c["C1"]["dP_A_max_Pa"] == pytest.approx(18000.0)
    assert req_c["C1"]["dP_B_max_Pa"] == pytest.approx(12000.0)
    assert req_c["C2"]["dP_A_max_Pa"] == pytest.approx(21000.0)
    assert req_c["C2"]["dP_B_max_Pa"] == pytest.approx(14000.0)


def test_r3_h2_y1_import_rejects_unsupported_fields_and_keeps_exact_density(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")
    base_cond = {"condition_id": "C1", "T_in_A_K": 420.0, "P_in_A_Pa": 190000.0, "mass_flow_A_kg_s": 0.02, "T_in_B_K": 300.0, "P_in_B_Pa": 101325.0, "mass_flow_B_kg_s": 0.08}

    # Unsupported outlet limits rejected with Chinese field list before mutating widgets.
    f_out = tmp_path / "outlet.json"
    f_out.write_text(json.dumps({
        "conditions": [base_cond],
        "parametric_requirements": {"conditions": {"C1": {"dP_A_max_Pa": 15000.0, "dP_B_max_Pa": 10000.0, "Q_min_W": 50000.0, "T_out_B_max_K": 340.0, "P_out_A_min_Pa": 181000.0}}},
    }), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(f_out), ""))
    cfg_w.import_conditions_json()
    assert "工况导入失败" in page.status.text()
    assert "T_out_B_max_K" in page.status.text() and "P_out_A_min_Pa" in page.status.text()
    assert cfg_w._cond_rows[0].to_raw_dict()["dP_A_max_Pa"] == "18000"

    # Unsupported Q_ref_W rejected before mutating widgets.
    f_ref = tmp_path / "ref.json"
    f_ref.write_text(json.dumps({
        "conditions": [base_cond],
        "parametric_requirements": {"Q_ref_W": 44000.0, "conditions": {"C1": {"dP_A_max_Pa": 15000.0, "dP_B_max_Pa": 10000.0}}},
    }), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(f_ref), ""))
    cfg_w.import_conditions_json()
    assert "工况导入失败" in page.status.text() and "Q_ref_W" in page.status.text()
    assert cfg_w._cond_rows[0].to_raw_dict()["dP_A_max_Pa"] == "18000"

    # Y1: arbitrary positive finite densities round-trip exactly without rounding or clamping.
    for dens in (8310.25, 89.0, 8310.12345):
        f_d = tmp_path / f"dens_{dens}.json"
        f_d.write_text(json.dumps({
            "conditions": [base_cond],
            "parametric_requirements": {"solid_density_kg_m3": dens, "conditions": {"C1": {"dP_A_max_Pa": 15000.0, "dP_B_max_Pa": 10000.0}}},
        }), encoding="utf-8")
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(f_d), ""))
        cfg_w.import_conditions_json()
        args = cfg_w.build_study_arguments(page.capture_case())
        assert args["parametric_requirements"]["solid_density_kg_m3"] == dens

    # Y1: non-positive or non-numeric densities rejected before mutating widgets.
    for bad_d in (0, -1, "abc"):
        cfg_w.solid_density.setText("8310.25")
        f_bad = tmp_path / f"bad_d_{bad_d}.json"
        f_bad.write_text(json.dumps({
            "conditions": [base_cond],
            "parametric_requirements": {"solid_density_kg_m3": bad_d, "conditions": {"C1": {"dP_A_max_Pa": 15000.0, "dP_B_max_Pa": 10000.0}}},
        }), encoding="utf-8")
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(f_bad), ""))
        cfg_w.import_conditions_json()
        assert "工况导入失败" in page.status.text()
        assert cfg_w.solid_density.value() == pytest.approx(8310.25)


def test_r3_h3_velocity_snapshot_persists_and_blocks_until_refreshed(window):
    from tm1.applications.optimization import optimization_job as study

    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config
    window.combo_inlet_modeA.setCurrentIndex(0)
    window.le_uA.setText("6")
    cfg_w.use_current_condition()
    old_flow = float(cfg_w._cond_rows[0].to_raw_dict()["mass_flow_A_kg_s"])
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("25000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("15000")

    # Save velocity snapshot preset, add a row, restore preset -> stored flow & signature preserved.
    preset = window.case_files.capture_current_preset("vel-snap")
    cfg_w.add_condition_row()
    window.case_files.apply_user_preset(preset, show_notice=False)
    assert float(cfg_w._cond_rows[0].to_raw_dict()["mass_flow_A_kg_s"]) == pytest.approx(old_flow, rel=1e-9)
    assert cfg_w._cond_rows[0].case_signature is not None

    # Change Case inlet pressure -> row does NOT auto-mutate, submit blocks until explicit Use Current.
    window.le_PinA.setText("210000")
    page.refresh_setup()
    with pytest.raises(ValueError, match="公共工况已改，请点“使用当前”更新工况行"):
        cfg_w.build_study_arguments(page.capture_case())

    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("25000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("15000")
    cfg_new = page.capture_case()
    expected_flow = study.condition_inputs(cfg_new, None)[0][2]
    args = cfg_w.build_study_arguments(cfg_new)
    assert args["conditions"][0]["P_in_A_Pa"] == pytest.approx(210000.0)
    assert args["conditions"][0]["mass_flow_A_kg_s"] == pytest.approx(expected_flow, rel=1e-9)
    assert args["conditions"][0]["mass_flow_A_kg_s"] != pytest.approx(old_flow, rel=1e-3)

    # Manually edited flow clears signature and stays untouched when Case pressure changes.
    cfg_w._cond_rows[0].fields["mass_flow_A_kg_s"].setText("0.015")
    assert cfg_w._cond_rows[0].case_signature is None
    window.le_PinA.setText("220000")
    args_man = cfg_w.build_study_arguments(page.capture_case())
    assert args_man["conditions"][0]["mass_flow_A_kg_s"] == pytest.approx(0.015)


def test_r3_m1_flipped_point_low_re_uses_coarse_source(window):
    page = window.optimization
    # Case 1: flipped point has fine_max B=11.67% and raw_coarse_max B=10.50% -> must show coarse 10.50%.
    rep = _apply_backend_rec_record(rows_spec=[
        {"index": 0, "exploration_eligible": True, "fine_status": "flipped", "flip_reasons": ["dp flipped"]},
        {"index": 1, "exploration_eligible": True, "fine_status": "flipped", "flip_reasons": ["rounding flipped"]},
    ])
    rep["history"][0]["fine_low_re_heat_share_max"] = {"A": 0.01, "B": 0.1167}
    rep["fine_checks"]["0"]["low_re_heat_share"] = {"fine_max": {"A": 0.01, "B": 0.1167}, "raw_coarse_max": {"A": 0.005, "B": 0.1049689424}}
    rep["history"][1]["fine_low_re_heat_share_max"] = {"A": None, "B": None}
    rep["fine_checks"]["1"]["low_re_heat_share"] = {"fine_max": {"A": None, "B": None}, "raw_coarse_max": {"A": 0.0, "B": 0.014}}

    page.show_pareto(rep)
    page.select_design(0)
    spec0 = {r.label: r.value for r in page.selected_panel._data.spec_rows}
    assert spec0["当前网格"] == "粗网评估"
    assert "10.50%" in spec0["低 Re 占比"] and "11.67%" not in spec0["低 Re 占比"]

    page.select_design(1)
    spec1 = {r.label: r.value for r in page.selected_panel._data.spec_rows}
    assert "1.40%" in spec1["低 Re 占比"]


def test_r3_m2_live_summary_does_not_call_infeasible_points_feasible(window):
    from tm1.applications.gui.ui.parametric_opt_state import parametric_live_summary

    r0 = _parametric_report()["history"][0]
    r0["feasible"] = False
    r0["objectives"]["feasible"] = False
    r0["objectives"]["R"] = 1.337
    r0["objectives"]["U"] = 1.176
    live = parametric_live_summary(_parametric_report(history=[r0]))
    assert live["best_value"] == "暂无可行"
    assert "1.337" not in live["best_value"]


def test_r3_m3_narrow_drawer_width_with_failed_rows_and_long_condition_ids(window):
    from PySide6.QtWidgets import QApplication, QScrollArea

    page = window.optimization
    window.resize(1280, 720)
    window.show()
    window.workbench.switch_tab("pareto")

    # Mix completed + failed rows with long condition IDs and long failure reason.
    rep = _apply_backend_rec_record(n_conditions=2, rows_spec=[
        {"index": 0, "formal_eligible": True, "fine_status": "passed_formal"},
    ])
    for i, cid in enumerate(("C1_G08_scaled_nominal_hot", "C2_G10_scaled_peak_load")):
        old_id = rep["conditions"][i]["condition_id"]
        rep["conditions"][i]["condition_id"] = cid
        rep["parametric_requirements"]["conditions"][cid] = rep["parametric_requirements"]["conditions"].pop(old_id)
        for ck_map in (rep["history"][0]["constraint_checks"], rep["fine_checks"]["0"]["fine_constraint_checks"]):
            ck_map[cid] = ck_map.pop(old_id)
    for obj in (rep["history"][0]["objectives"], rep["history"][0]["fine_objectives"], rep["fine_checks"]["0"]["fine_objectives"]):
        obj["governing_heat_condition"] = "C1_G08_scaled_nominal_hot"
        obj["governing_dp_condition"] = "C2_G10_scaled_peak_load"
    rep["history"].append({
        "index": 1, "phase": "initial", "status": "failed", "failure_kind": "applicability",
        "reason": "experimental calibration unavailable for active side A: air HX velocity 31.4 m/s exceeds upper limit",
        "params": {"L_cell_mm": 5.0, "t_wall_mm": 0.4},
    })
    rep["n_evaluated"], rep["n_failed"], rep["usable_fraction"] = 2, 1, 0.5
    page.show_pareto(rep)
    page.select_design(0)
    window.inspector_drawer._on_tab_changed(1)
    QApplication.processEvents()

    sc = page._selected_drawer_body.parentWidget()
    while sc is not None and not isinstance(sc, QScrollArea):
        sc = sc.parentWidget()
    assert sc is not None
    assert page._selected_drawer_body.width() <= sc.viewport().width() + 2
    assert "C1_G08_scaled_nominal_hot" in _all_widget_text(page._parametric_details_host)


def test_r3_l2_l3_draft_rejects_explicit_null_with_chinese_errors(window):
    from tm1.applications.gui.ui.parametric_opt_config import validate_parametric_draft

    page = window.optimization
    page.set_optimization_mode("parametric")
    base = page.parametric_config.capture_state()
    for key in ("conditions", "active_variables", "bounds", "parameters", "fine_check"):
        bad = deepcopy(base)
        bad[key] = None
        with pytest.raises(ValueError) as exc_info:
            validate_parametric_draft(bad)
        msg = str(exc_info.value)
        assert "参数优化草稿" in msg
        assert "Invalid parametric" not in msg and "Unsupported" not in msg


def test_r3_l4_command_palette_d1_has_no_misleading_ctrl_enter_shortcut(window):
    from tm1.applications.gui.ui.command_palette import build_actions

    cmd = next(a for a in build_actions(window) if a.title == "开始连续场优化")
    assert cmd.shortcut == ""


def test_r3_l5_zero_usable_paused_cancelled_uses_warn_icon(window):
    page = window.optimization
    for st in ("paused", "cancelled"):
        rep = _parametric_report(status=st, stage="initial", history=[], recommendation_track="not_final_checked")
        page.show_pareto(rep)
        assert page._fail_card_icon_tone == "warn"
    rep_fail = _parametric_report(status="failed", stage="finished", history=[], recommendation_track="none")
    page.show_pareto(rep_fail)
    assert page._fail_card_icon_tone == "err"


def test_r4_h1_z1_snapshot_blocks_stale_shortcut_without_refresh_and_allows_mass_flow_geometry_edit(window, tmp_path, monkeypatch):
    from PySide6.QtGui import QKeySequence, QShortcut
    from tm1.applications.optimization import optimization_job as study

    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config
    submitted: list[dict[str, Any]] = []
    job = controlled_job(window, monkeypatch)
    orig_submit = window.worker_link.submit_job

    def _spy_submit(key, route, args, cpu_limit):
        submitted.append({"route": route, "args": deepcopy(args)})
        return orig_submit(key, route, args, cpu_limit)

    monkeypatch.setattr(window.worker_link, "submit_job", _spy_submit)
    monkeypatch.setattr(panel, "optimization_output_dir", lambda: tmp_path)

    # 1. Velocity inlet (6 m/s): click Use Current, fill dP, switch to setup tab, edit PinA -> 210000 Pa.
    window.combo_inlet_modeA.setCurrentIndex(0)
    window.le_uA.setText("6")
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")
    window.workbench.switch_tab("layout")
    window.le_PinA.setText("210000")

    # Fire both Ctrl+Return and Ctrl+Enter directly from setup tab WITHOUT refresh_setup().
    shortcuts = [s for s in window.findChildren(QShortcut) if s.key() in (QKeySequence("Ctrl+Return"), QKeySequence("Ctrl+Enter"))]
    assert len(shortcuts) == 2
    for sc in shortcuts:
        sc.activated.emit()
        assert len(submitted) == 0
        assert "公共工况已改，请点“使用当前”更新工况行" in page.status.text()
        assert "C1" in page.status.text()

    # Clicking Use Current again updates row & signature; submit sends matching 210 kPa + converted flow.
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")
    cfg_now = page.capture_case()
    expected_flow = study.condition_inputs(cfg_now, None)[0][2]
    shortcuts[0].activated.emit()
    assert len(submitted) == 1
    assert job.args["conditions"][0]["P_in_A_Pa"] == pytest.approx(210000.0)
    assert job.args["conditions"][0]["mass_flow_A_kg_s"] == pytest.approx(expected_flow, rel=1e-9)
    page._study_key = None; page._launching = False; page._set_busy(False)

    # Velocity row also blocks when geometry changes (le_L).
    orig_l = window.le_L.text()
    window.le_L.setText("200")
    with pytest.raises(ValueError, match="公共工况已改，请点“使用当前”更新工况行"):
        cfg_w.build_study_arguments(page.capture_case())
    window.le_L.setText(orig_l)

    # 2. Z1: both sides mass-flow -> geometry edit MUST NOT block; pressure edit MUST block via shortcut.
    window.combo_inlet_modeA.setCurrentIndex(1)
    window.combo_inlet_modeB.setCurrentIndex(1)
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")
    window.le_L.setText("200")
    args_mf = cfg_w.build_study_arguments(page.capture_case())
    assert args_mf["conditions"][0]["P_in_A_Pa"] == pytest.approx(210000.0)
    window.le_L.setText(orig_l)

    window.le_PinA.setText("225000")
    before_n = len(submitted)
    shortcuts[1].activated.emit()
    assert len(submitted) == before_n
    assert "公共工况已改，请点“使用当前”更新工况行" in page.status.text()


def test_r4_h2_integer_density_exact_roundtrip_json_and_preset(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config
    base_cond = {"condition_id": "C1", "T_in_A_K": 420.0, "P_in_A_Pa": 190000.0, "mass_flow_A_kg_s": 0.02, "T_in_B_K": 300.0, "P_in_B_Pa": 101325.0, "mass_flow_B_kg_s": 0.08}
    values = (1000001, 1234567, 987654321, 8310.25, 89, 8310.12345, 1.23456789123e-7)

    for dens in values:
        # Path A: JSON import -> submit exact.
        f_d = tmp_path / f"r4_dens_{dens}.json"
        f_d.write_text(json.dumps({
            "conditions": [base_cond],
            "parametric_requirements": {"solid_density_kg_m3": dens, "conditions": {"C1": {"dP_A_max_Pa": 15000.0, "dP_B_max_Pa": 10000.0}}},
        }), encoding="utf-8")
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(f_d), ""))
        cfg_w.import_conditions_json()
        args_imp = cfg_w.build_study_arguments(page.capture_case())
        assert args_imp["parametric_requirements"]["solid_density_kg_m3"] == float(dens)

        # Path B: manual input -> preset save/restore -> submit exact.
        cfg_w.solid_density.setText(str(dens))
        preset = window.case_files.capture_current_preset(f"dens-{dens}")
        cfg_w.solid_density.setText("7900")
        window.case_files.apply_user_preset(preset, show_notice=False)
        args_pre = cfg_w.build_study_arguments(page.capture_case())
        assert args_pre["parametric_requirements"]["solid_density_kg_m3"] == float(dens)


def test_r4_m1_rename_and_limits_keep_signature_while_physical_edit_clears_it(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config
    window.combo_inlet_modeA.setCurrentIndex(0)
    window.le_uA.setText("6")
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")

    # Rename C1 -> summer keeps signature and blocks on PinA edit naming summer.
    cfg_w._cond_rows[0].id_edit.setText("summer")
    window.le_PinA.setText("210000")
    with pytest.raises(ValueError) as exc_info:
        cfg_w.build_study_arguments(page.capture_case())
    assert "summer" in str(exc_info.value) and "公共工况已改，请点“使用当前”更新工况行" in str(exc_info.value)

    # Editing a physical field clears signature (row becomes manual) -> submit succeeds with manual flow.
    cfg_w._cond_rows[0].fields["mass_flow_A_kg_s"].setText("0.015")
    args_man = cfg_w.build_study_arguments(page.capture_case())
    assert args_man["conditions"][0]["condition_id"] == "summer"
    assert args_man["conditions"][0]["mass_flow_A_kg_s"] == pytest.approx(0.015)

    # Added and imported rows have no signature and never block on Case change.
    cfg_w.add_condition_row()
    cfg_w._cond_rows[1].fields["dP_A_max_Pa"].setText("18000")
    cfg_w._cond_rows[1].fields["dP_B_max_Pa"].setText("12000")
    window.le_PinA.setText("220000")
    assert len(cfg_w.build_study_arguments(page.capture_case())["conditions"]) == 2

    base_cond = {"condition_id": "C_imp", "T_in_A_K": 420.0, "P_in_A_Pa": 190000.0, "mass_flow_A_kg_s": 0.02, "T_in_B_K": 300.0, "P_in_B_Pa": 101325.0, "mass_flow_B_kg_s": 0.08}
    f_imp = tmp_path / "imp_nosig.json"
    f_imp.write_text(json.dumps({
        "conditions": [base_cond],
        "parametric_requirements": {"conditions": {"C_imp": {"dP_A_max_Pa": 15000.0, "dP_B_max_Pa": 10000.0}}},
    }), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(f_imp), ""))
    cfg_w.import_conditions_json()
    window.le_PinA.setText("230000")
    assert cfg_w.build_study_arguments(page.capture_case())["conditions"][0]["condition_id"] == "C_imp"


def test_r4_m2_long_id_failure_detail_wraps_and_hides_on_collapse(window):
    from PySide6.QtWidgets import QApplication, QPushButton, QScrollArea

    page = window.optimization
    cid1 = "C1_G08_scaled_nominal_hot_water_outlet_condition_A_at_steady_state"
    cid2 = "C2_G10_scaled_peak_load_water_outlet_condition_B_at_steady_state"
    rep = _apply_backend_rec_record(n_conditions=2, rows_spec=[
        {"index": 0, "formal_eligible": True, "fine_status": "passed_formal"},
    ])
    for i, cid in enumerate((cid1, cid2)):
        old_id = rep["conditions"][i]["condition_id"]
        rep["conditions"][i]["condition_id"] = cid
        rep["parametric_requirements"]["conditions"][cid] = rep["parametric_requirements"]["conditions"].pop(old_id)
        for ck_map in (rep["history"][0]["constraint_checks"], rep["fine_checks"]["0"]["fine_constraint_checks"]):
            ck_map[cid] = ck_map.pop(old_id)
    for obj in (rep["history"][0]["objectives"], rep["history"][0]["fine_objectives"], rep["fine_checks"]["0"]["fine_objectives"]):
        obj["governing_heat_condition"] = cid1
        obj["governing_dp_condition"] = cid2
    rep["history"].append({
        "index": 1, "phase": "initial", "status": "failed", "failure_kind": "water_state",
        "reason": f"{cid1}: water state error on unbrokenIdentifierTokenWithoutAnySpaces1234567890",
        "params": {"L_cell_mm": 5.0, "t_wall_mm": 0.4},
    })
    rep["n_evaluated"], rep["n_failed"], rep["usable_fraction"] = 2, 1, 0.5

    for w_px, h_px in ((1280, 720), (1440, 900)):
        window.resize(w_px, h_px)
        window.show()
        window.workbench.switch_tab("pareto")
        page.show_pareto(rep)
        page.select_design(0)
        window.inspector_drawer._on_tab_changed(1)
        QApplication.processEvents()

        sc = page._selected_drawer_body.parentWidget()
        while sc is not None and not isinstance(sc, QScrollArea):
            sc = sc.parentWidget()
        assert sc is not None
        assert page._selected_drawer_body.width() <= sc.viewport().width() + 2

        # Click failed candidate row -> detail shows, wraps within viewport, preserves raw ID in tooltip & stripped text.
        btns = page._failed_list_wrap.findChildren(QPushButton)
        assert len(btns) == 1
        btns[0].click()
        QApplication.processEvents()
        assert not page.failed_detail_label.isHidden()
        assert page._selected_drawer_body.width() <= sc.viewport().width() + 2
        assert cid1 in page.failed_detail_label.toolTip()
        assert cid1 in page.failed_detail_label.text().replace("\u200b", "")
        det_w = max(1, page.failed_detail_label.width())
        assert page.failed_detail_label.height() >= page.failed_detail_label.heightForWidth(det_w) - 2
        from PySide6.QtWidgets import QLabel
        gov_val_lbl = next(lb for lb in page._parametric_details_host.findChildren(QLabel) if cid1 in lb.text().replace("\u200b", ""))
        assert gov_val_lbl.height() >= gov_val_lbl.heightForWidth(max(1, gov_val_lbl.width())) - 2
        gov_key_lbl = next(lb for lb in page._parametric_details_host.findChildren(QLabel) if lb.text() == "换热控制")
        assert gov_key_lbl.width() > 48

        # Collapse failed list -> detail hides and width remains within viewport.
        page._toggle_failed_list()
        QApplication.processEvents()
        assert page.failed_detail_label.isHidden()
        assert page._selected_drawer_body.width() <= sc.viewport().width() + 2


def test_r4_m3_l1_zero_prepare_case_on_hidden_page_d1_typing_and_restore(window, monkeypatch):
    from tm1.preprocess import api as preprocess_api

    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config
    calls: list[Any] = []
    real_prepare = preprocess_api.prepare_case

    def _spy_prepare(*args, **kwargs):
        calls.append(kwargs.get("case_id"))
        return real_prepare(*args, **kwargs)

    monkeypatch.setattr(preprocess_api, "prepare_case", _spy_prepare)
    window.combo_inlet_modeA.setCurrentIndex(0)
    window.le_uA.setText("6")
    cfg_w.use_current_condition()
    assert len(calls) == 1

    # Reset counter: switching to D1, capturing preset, editing D1 controls, typing PinA with a real cached
    # result containing run_provenance.preset (test_passive.py method), and restoring an out-of-window velocity
    # preset must invoke prepare_case ZERO times while really capturing each intermediate pressure.
    from types import SimpleNamespace
    from PySide6.QtTest import QTest
    from tm1.applications.gui.ui.ui_builders import reveal_parameter

    calls.clear()
    preset_ok = window.case_files.capture_current_preset("vel-r4")
    page.set_optimization_mode("continuous")
    d1_preset = window.case_files.capture_current_preset("d1-r4")
    page.parameters["n_init"].setValue(page.parameters["n_init"].value() + 1)
    page.edit_common_settings()
    reveal_parameter(window, window.le_PinA)
    QTest.qWait(50)
    window.le_PinA.setFocus()
    window.le_PinA.selectAll()
    captured_pressures: list[float] = []
    with monkeypatch.context() as mp:
        prior = SimpleNamespace(metadata={"run_provenance": {"preset": d1_preset}})
        mp.setattr(window.cache, "get_result", lambda *a, **kw: prior)
        orig_capture = window.case_files.capture_current_preset

        def _spy_capture(*a, **kw):
            txt = window.le_PinA.text().strip()
            if txt:
                captured_pressures.append(float(txt))
            return orig_capture(*a, **kw)

        mp.setattr(window.case_files, "capture_current_preset", _spy_capture)
        QTest.keyClicks(window.le_PinA, "210")
    assert all(p in captured_pressures for p in (2000.0, 21000.0, 210000.0))
    assert calls == []

    preset_bad_u = deepcopy(preset_ok)
    preset_bad_u["line_edits"]["le_uA"] = "2"
    window.case_files.apply_user_preset(preset_bad_u, show_notice=False)
    assert calls == []
    assert cfg_w._cond_rows[0].to_raw_dict()["mass_flow_A_kg_s"] != ""

    # Explicit Use Current click on out-of-window 2 m/s refuses copy, emits warning notice, and preserves old row.
    before_click = cfg_w._cond_rows[0].to_raw_dict(include_signature=True)
    notices: list[tuple[str, str, str]] = []
    cfg_w.notice_emitted.connect(lambda t, m, k: notices.append((t, m, k)))
    cfg_w.use_current_condition()
    assert len(notices) == 1 and "换算失败" in notices[0][0]
    assert cfg_w._cond_rows[0].to_raw_dict(include_signature=True) == before_click


def test_r5_h1_velocity_copy_refuses_zones_unedited_and_edited(window, tmp_path, monkeypatch):
    from tm1.applications.optimization import optimization_job as study

    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config
    controlled_job(window, monkeypatch)
    submits: list[dict[str, Any]] = []
    orig_submit = window.worker_link.submit_job

    def _spy_submit(key, route, args, cpu_limit):
        submits.append(deepcopy(args))
        return orig_submit(key, route, args, cpu_limit)

    monkeypatch.setattr(window.worker_link, "submit_job", _spy_submit)
    monkeypatch.setattr(panel, "optimization_output_dir", lambda: tmp_path)

    # Shanghai 3D cfd_smooth, A velocity 6 m/s, B mass flow.
    window.combo_df_mode.setCurrentIndex(window.combo_df_mode.findData("cfd_smooth"))
    window.combo_inlet_modeA.setCurrentIndex(0)
    window.combo_inlet_modeB.setCurrentIndex(1)
    window.le_uA.setText("6")
    uniform_flow = study.condition_inputs(page.capture_case(), None)[0][2]

    # Pre-seed an identifiable row so we prove a refused copy never overwrites existing rows.
    cfg_w._cond_rows[0].fields["mass_flow_A_kg_s"].setText("0.0111")
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")
    before = [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows]

    notices: list[tuple[str, str, str]] = []
    cfg_w.notice_emitted.connect(lambda t, m, k: notices.append((t, m, k)))

    for edited_left in (False, True):
        notices.clear()
        window.chk_zones.setChecked(True)
        window.combo_zone_axis.setCurrentIndex(2)  # 2D grid 2x2 default 6 mm / 0.3 mm
        if edited_left:
            for r_idx in (0, 2):
                window.zone_table.item(r_idx, 4).setText("5.5")
                window.zone_table.item(r_idx, 5).setText("0.45")
        cfg_w.use_current_condition()
        assert len(notices) == 1 and ("分区" in notices[0][1] or "连续场" in notices[0][1])
        assert [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows] == before

        # Turning zones off does not submit any zoned flow; fresh Use Current sends exact uniform flow.
        window.chk_zones.setChecked(False)
        cfg_w.use_current_condition()
        cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
        cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")
        before_submits = len(submits)
        page.start()
        assert len(submits) == before_submits + 1
        assert submits[-1]["conditions"][0]["mass_flow_A_kg_s"] == pytest.approx(uniform_flow, rel=1e-9)
        page._study_key = None; page._launching = False; page._set_busy(False)
        # Restore pre-seed row for the second iteration.
        cfg_w._cond_rows[0].fields["mass_flow_A_kg_s"].setText("0.0111")
        cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
        cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")
        before = [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows]


def test_r5_h2_dual_mass_flow_copy_with_invalid_nz_keeps_signature(window):
    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config
    window.combo_inlet_modeA.setCurrentIndex(1)
    window.combo_inlet_modeB.setCurrentIndex(1)

    for row_name in ("C1", "summer"):
        window.le_PinA.setText("192362.40144727775")
        window.le_Nz.setText("1")
        cfg_w.use_current_condition()
        assert cfg_w._cond_rows[0].case_signature is not None
        assert set(cfg_w._cond_rows[0].case_signature) == {"fluid_A", "fluid_B"}
        if row_name != "C1":
            cfg_w._cond_rows[0].id_edit.setText(row_name)
        cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
        cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")

        # Fix grid Nz=10 and change PinA -> submit MUST block naming row_name.
        window.le_Nz.setText("10")
        window.le_PinA.setText("210000")
        with pytest.raises(ValueError) as exc_info:
            cfg_w.build_study_arguments(page.capture_case())
        assert row_name in str(exc_info.value) and "公共工况已改，请点“使用当前”更新工况行" in str(exc_info.value)

    # Velocity side with Nz=1 still uses strict read and refuses copy, preserving existing rows.
    before = [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows]
    notices: list[tuple[str, str, str]] = []
    cfg_w.notice_emitted.connect(lambda t, m, k: notices.append((t, m, k)))
    window.combo_inlet_modeA.setCurrentIndex(0)
    window.le_uA.setText("6")
    window.le_Nz.setText("1")
    cfg_w.use_current_condition()
    assert len(notices) == 1
    assert [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows] == before
    window.le_Nz.setText("10")


def test_r5_h3_empty_inlet_temp_refuses_copy_preserves_rows_and_d1_save(window):
    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config

    # Build two valid rows: nominal + peak (445.3 K, dP_B=17000 Pa).
    cfg_w.use_current_condition()
    cfg_w._cond_rows[0].id_edit.setText("nominal")
    cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
    cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")
    cfg_w.add_condition_row()
    cfg_w._cond_rows[1].id_edit.setText("peak")
    cfg_w._cond_rows[1].fields["T_in_A_K"].setText("445.3")
    cfg_w._cond_rows[1].fields["dP_A_max_Pa"].setText("22000")
    cfg_w._cond_rows[1].fields["dP_B_max_Pa"].setText("17000")
    before = [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows]
    assert len(before) == 2 and before[0].get("case_signature") is not None

    # Clear inlet A temperature and click Use Current -> no exception, Chinese notice, both rows intact.
    orig_t = window.le_TinA.text()
    window.le_TinA.setText("")
    notices: list[tuple[str, str, str]] = []
    cfg_w.notice_emitted.connect(lambda t, m, k: notices.append((t, m, k)))
    cfg_w.use_current_condition()
    assert len(notices) == 1 and "入口温度" in notices[0][1]
    assert len(cfg_w._cond_rows) == 2
    assert [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows] == before

    # Restore valid temperature, switch to D1 -> session save succeeds and keeps both rows.
    window.le_TinA.setText(orig_t)
    page.set_optimization_mode("continuous")
    assert window.case_files.save_session() is True
    assert [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows] == before


def test_r6_h1_dual_mass_flow_copy_refuses_air_pressure_limit_both_sides(window, monkeypatch):
    from tm1.preprocess import api as preprocess_api

    page = window.optimization
    page.set_optimization_mode("parametric")
    cfg_w = page.parametric_config
    prep_calls: list[Any] = []
    monkeypatch.setattr(preprocess_api, "prepare_case", lambda *a, **kw: prep_calls.append((a, kw)))
    notices: list[tuple[str, str, str]] = []
    cfg_w.notice_emitted.connect(lambda t, m, k: notices.append((t, m, k)))

    for air_side in ("A", "B"):
        window.case_files.load_named_preset("Shanghai (3D Gyroid)")
        page.set_optimization_mode("parametric")
        window.combo_inlet_modeA.setCurrentIndex(1)
        window.combo_inlet_modeB.setCurrentIndex(1)
        if air_side == "B":
            window.combo_fluidB.setCurrentIndex(window.combo_fluidB.findText("Air"))
            window.le_PinB.setText("150000")
        cfg_w.use_current_condition()
        cfg_w._cond_rows[0].id_edit.setText("nominal")
        cfg_w._cond_rows[0].fields["dP_A_max_Pa"].setText("18000")
        cfg_w._cond_rows[0].fields["dP_B_max_Pa"].setText("12000")
        cfg_w.add_condition_row()
        cfg_w._cond_rows[1].id_edit.setText("peak")
        cfg_w._cond_rows[1].fields["T_in_A_K"].setText("445.3")
        cfg_w._cond_rows[1].fields["dP_A_max_Pa"].setText("22000")
        cfg_w._cond_rows[1].fields["dP_B_max_Pa"].setText("17000")
        before = [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows]

        # At 10 MPa air limit: refuse copy, emit Chinese notice, keep both rows & signatures intact.
        p_edit = getattr(window, f"le_Pin{air_side}")
        p_edit.setText("10000000")
        notices.clear()
        cfg_w.use_current_condition()
        assert len(notices) == 1 and "10 MPa" in notices[0][1] and f"流体 {air_side}" in notices[0][1]
        assert len(cfg_w._cond_rows) == 2
        assert [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows] == before

        # Repair pressure to 210 kPa -> D1 save_session succeeds and keeps both original rows.
        p_edit.setText("210000")
        page.set_optimization_mode("continuous")
        assert window.case_files.save_session() is True
        assert [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows] == before

    # Boundary below limit (9999 kPa) copies cleanly with signature even when Nz=1, with 0 prepare_case calls.
    window.case_files.load_named_preset("Shanghai (3D Gyroid)")
    page.set_optimization_mode("parametric")
    window.combo_inlet_modeA.setCurrentIndex(1)
    window.combo_inlet_modeB.setCurrentIndex(1)
    window.le_PinA.setText("9999000")
    window.le_Nz.setText("1")
    cfg_w.use_current_condition()
    assert len(cfg_w._cond_rows) == 1
    assert cfg_w._cond_rows[0].to_raw_dict()["P_in_A_Pa"] == "9999000"
    assert cfg_w._cond_rows[0].case_signature is not None
    assert set(cfg_w._cond_rows[0].case_signature) == {"fluid_A", "fluid_B"}
    assert prep_calls == []
    window.le_Nz.setText("10")


# ── PR 5b tests (carryover R2-L1, R4-M1 + fine check, C2, 3D load, export, Quick->BO) ──


def test_r2_l1_blocked_coarse_front_line_and_list_use_coarse_only(window):
    page = window.optimization
    page.set_optimization_mode("parametric")
    rep = _parametric_report(
        n_conditions=2,
        has_q_min=True,
        recommendation_track="not_final_checked",
        history=[
            {
                "index": 0, "phase": "initial", "status": "completed",
                "x_decision": [6.5, 0.45],
                "params": {"L_cell_mm": 6.5, "t_wall_mm": 0.45},
                "objectives": {
                    "objective_mode": "pareto_q_dp", "U": 1.150, "R": 0.850,
                    "heat_objective_unit": "1", "governing_heat_condition": "C1",
                    "governing_dp_condition": "C1", "governing_dp_side": "A",
                    "core_mass_kg": 1.5, "envelope_volume_m3": 0.002, "feasible": True, "max_violation": 0.0,
                },
                "fine_objectives": {
                    "objective_mode": "pareto_q_dp", "U": 1.142, "R": 0.862,
                    "heat_objective_unit": "1", "governing_heat_condition": "C1",
                    "governing_dp_condition": "C1", "governing_dp_side": "A",
                    "core_mass_kg": 1.5, "envelope_volume_m3": 0.002, "feasible": True, "max_violation": 0.0,
                },
                "constraint_checks": {"C1": {"Q_W": 69000.0, "dP_A_Pa": 21250.0, "dP_B_Pa": 9000.0}},
                "feasible": True, "point_verification_status": "passed_exploration",
            },
            {
                "index": 1, "phase": "iteration", "status": "completed",
                "x_decision": [7.0, 0.40],
                "params": {"L_cell_mm": 7.0, "t_wall_mm": 0.40},
                "objectives": {
                    "objective_mode": "pareto_q_dp", "U": 1.128, "R": 0.810,
                    "heat_objective_unit": "1", "governing_heat_condition": "C1",
                    "governing_dp_condition": "C1", "governing_dp_side": "A",
                    "core_mass_kg": 1.4, "envelope_volume_m3": 0.002, "feasible": True, "max_violation": 0.0,
                },
                "constraint_checks": {"C1": {"Q_W": 67680.0, "dP_A_Pa": 20250.0, "dP_B_Pa": 8800.0}},
                "feasible": True, "point_verification_status": "pending_fine_check",
            },
        ],
        fine_checks={
            "0": {
                "design_index": 0, "point_verification_status": "passed_exploration",
                "fine_constraint_checks": {"C1": {"Q_W": 68520.0, "dP_A_Pa": 21550.0, "dP_B_Pa": 9100.0}},
                "rounding": {"applied": False, "analytic_feasible": True, "rounded_x_decision": [6.5, 0.45]},
            }
        },
    )
    rep["recommended_indices"] = []
    rep["verified_pareto_indices"] = []
    rep["coarse_pareto_indices"] = [0, 1]
    rep["pareto_indices"] = [0, 1]

    page.show_pareto(rep)
    page.select_design(0)
    # Front line in ParetoView must use pure coarse coordinates (0.810, 1.128) and (0.850, 1.150), NEVER fine 0.862/1.142.
    ax = page.pareto_view.figure.axes[0]
    step_lines = [ln for ln in ax.get_lines() if len(ln.get_xdata()) >= 4]
    assert step_lines, "expected coarse front step line"
    xs = [float(v) for v in step_lines[0].get_xdata()]
    ys = [float(v) for v in step_lines[0].get_ydata()]
    assert any(abs(v - 0.850) < 1e-9 for v in xs) and any(abs(v - 0.810) < 1e-9 for v in xs)
    assert not any(abs(v - 0.862) < 1e-9 for v in xs)
    assert any(abs(v - 1.150) < 1e-9 for v in ys) and not any(abs(v - 1.142) < 1e-9 for v in ys)
    # Front list items must also be sorted and valued from coarse objectives only.
    front_items = page.selected_panel._data.front_items
    assert [(it.index, it.primary_text) for it in front_items] == [(1, "0.810"), (0, "0.850")]


def test_r4_m1_soft_break_all_ascii_separators_and_drawer_width(window):
    from PySide6.QtWidgets import QApplication, QLabel, QScrollArea

    page = window.optimization
    page.set_optimization_mode("parametric")
    long_id = "G08@InletA@420K@HighLoad@WaterLoop@ValveOpen@LowReturn@NominalPower"
    long_fail_id = "G10#OutletB+Peak=9999Pa@Overheat@BoilingMarginExceeded@WaterLoop"
    rep = _parametric_report(n_conditions=1, has_q_min=True)
    rep["conditions"][0]["condition_id"] = long_id
    rep["parametric_requirements"]["conditions"] = {
        long_id: rep["parametric_requirements"]["conditions"]["C1"]
    }
    rep["history"][0]["objectives"]["governing_heat_condition"] = long_id
    rep["history"][0]["objectives"]["governing_dp_condition"] = long_id
    rep["history"][0]["constraint_checks"] = {long_id: rep["history"][0]["constraint_checks"]["C1"]}
    rep["history"].append({
        "index": 1, "phase": "iteration", "status": "failed",
        "failure_kind": "water_state", "reason": "boiling",
        "params": {"L_cell_mm": 5.2, "t_wall_mm": 0.35},
        "batch": {"conditions": [{"condition_id": long_fail_id, "status": "failed", "reason": "water_boiling_at_wall"}]},
    })
    rep["n_failed"] = 1
    rep["n_evaluated"] = 2

    page.show_pareto(rep)
    page.select_design(0)
    page._show_failed_candidate_detail(page._failed_items[0])

    orig_size = window.size()
    window.show()
    try:
        for w_px, h_px in ((1280, 720), (1440, 900)):
            window.resize(w_px, h_px)
            window.workbench.switch_tab("pareto")
            window.appearance.select_drawer_tab("opt", 1, open_drawer=True)
            QApplication.processEvents()
            scroll = next(
                s for s in window.inspector_drawer.findChildren(QScrollArea)
                if s.isAncestorOf(page._selected_drawer_body)
            )
            vp_w = scroll.viewport().width()
            assert page._selected_drawer_body.width() <= vp_w
            assert scroll.horizontalScrollBar().maximum() == 0
            gov_lbls = [
                lb for lb in page._parametric_details_host.findChildren(QLabel)
                if lb.toolTip() == long_id
            ]
            assert gov_lbls, "expected governing label preserving raw tooltip"
            lb = gov_lbls[0]
            assert "\u200b" in lb.text()
            fm = lb.fontMetrics()
            frags = [f for chunk in lb.text().split() for f in chunk.split("\u200b") if f]
            assert max(fm.horizontalAdvance(f) for f in frags) <= lb.width()
            assert lb.height() >= 2 * fm.height()
            assert page.parametric_cond_combo.currentData() == long_id
    finally:
        window.resize(orig_size)
        window.hide()


def test_single_point_fine_check_submit_cancel_and_stale_revision(window, tmp_path, monkeypatch):
    page = window.optimization
    page.set_optimization_mode("parametric")
    study_dir = tmp_path / "study_fc"
    study_dir.mkdir()
    rep = _parametric_report(
        n_conditions=1, has_q_min=True, recommendation_track="not_final_checked",
        fine_check_config={
            "enabled": False, "k_fine": 2, "max_extra_after_flips": 1, "max_fine_checks": 3,
            "fine_metric_tol": 0.005, "fine_dp_metric_tol": 0.015,
        },
        fine_checks={},
    )
    rep["history"][0]["point_verification_status"] = "pending_fine_check"
    rep["recommendation_revision"] = 3
    rep["recommended_indices"] = []
    rep["verified_pareto_indices"] = []
    rep["coarse_pareto_indices"] = [0]
    (study_dir / "optimization.json").write_text(json.dumps(rep), encoding="utf-8")

    # Updated record returned on completion or stale reload.
    rep_done = deepcopy(rep)
    rep_done["recommendation_revision"] = 4
    rep_done["recommendation_track"] = "exploration"
    rep_done["recommended_indices"] = [0]
    rep_done["verified_pareto_indices"] = [0]
    rep_done["history"][0]["point_verification_status"] = "passed_exploration"
    rep_done["history"][0]["fine_objectives"] = dict(rep_done["history"][0]["objectives"], R=0.74, U=1.12)
    rep_done["history"][0]["fine_batch"] = {
        "status": "completed",
        "conditions": [{"condition_id": "C1", "status": "completed"}],
    }
    rep_done["fine_checks"] = {
        "0": {
            "design_index": 0, "point_verification_status": "passed_exploration",
            "fine_metric_tol": 0.005, "fine_dp_metric_tol": 0.015,
            "fine_constraint_checks": {"C1": {"Q_W": 67200.0, "dP_A_Pa": 18500.0, "dP_B_Pa": 9100.0}},
            "rounding": {"applied": True, "analytic_feasible": True, "rounded_x_decision": [6.1, 0.4]},
        }
    }
    monkeypatch.setattr(panel, "read_record", lambda p: {"body": json.loads(Path(p).read_text(encoding="utf-8"))})

    submitted: list[tuple[str, str, dict[str, Any]]] = []
    actions: list[tuple[str, str]] = []
    monkeypatch.setattr(window.worker_link, "submit_job", lambda k, r, a, _c: submitted.append((k, r, deepcopy(a))))
    monkeypatch.setattr(window.worker_link, "job_action", lambda k, act: actions.append((k, act)))

    page.last_output_dir = study_dir
    page.show_pareto(rep)
    page.select_design(0)
    assert page.fine_check_button.isEnabled()

    # 1. Submit + Cancel: preserves existing report on Stage 2, pause button hidden, cancel sent.
    page.run_single_fine_check()
    assert len(submitted) == 1
    key1, route1, args1 = submitted[-1]
    assert route1 == "optimization.fine_check"
    Catalog().validate("optimization.fine_check", "args", args1)
    assert args1["mode"] == "single" and args1["design_index"] == 0 and args1["expected_revision"] == 3
    assert args1["fine_metric_tol"] == 0.005 and args1["fine_dp_metric_tol"] == 0.015
    assert not page.can_pause_active_job()
    page.cancel()
    assert actions == [(key1, "cancel")]
    page._job_state(key1, {"state": "cancelled", "error": None, "outputs": {}})
    assert page.is_idle() and page.stack.currentIndex() == 2
    assert page.report["recommendation_revision"] == 3 and page.fine_check_button.isEnabled()

    # 2. Stale revision: disk advanced to rev 4; late job fails with optimization.stale_recommendation -> reloads without overwrite.
    (study_dir / "optimization.json").write_text(json.dumps(rep_done), encoding="utf-8")
    page.run_single_fine_check()
    key2 = submitted[-1][0]
    page._job_state(key2, {
        "state": "failed",
        "error": {"code": "optimization.stale_recommendation", "message": "stale revision", "details": {}},
        "outputs": {},
    })
    assert page.is_idle() and page.report["recommendation_revision"] == 4
    assert "迟到细网结果未覆盖当前结果" in page.status.text()
    assert page.parametric_status_badge.text() == "探索推荐"
    assert not page.fine_check_button.isEnabled()

    # 3. Completed fine check reloads updated report and enables fine grid selector.
    page.show_pareto(rep)
    page.select_design(0)
    page.run_single_fine_check()
    key3 = submitted[-1][0]
    page._job_state(key3, {"state": "completed", "error": None, "outputs": {"report": str(study_dir / "optimization.json")}})
    assert page.is_idle() and page.report["recommendation_revision"] == 4
    assert page.parametric_grid_combo.currentData() == "fine"


def test_single_job_per_study_disables_controls_and_blocks_fine_check(window, tmp_path, monkeypatch):
    page = window.optimization
    page.set_optimization_mode("parametric")
    study_dir = tmp_path / "study_c2"
    study_dir.mkdir()
    rep = _parametric_report(n_conditions=1, has_q_min=True, recommendation_track="not_final_checked", fine_checks={})
    rep["history"][0]["point_verification_status"] = "pending_fine_check"
    rep["recommendation_revision"] = 1
    rep["recommended_indices"] = []
    rep["verified_pareto_indices"] = []
    rep["coarse_pareto_indices"] = [0]

    submitted: list[tuple[str, str, dict[str, Any]]] = []
    monkeypatch.setattr(window.worker_link, "submit_job", lambda k, r, a, _c: submitted.append((k, r, deepcopy(a))))

    page.last_output_dir = study_dir
    page.show_pareto(rep)
    page.select_design(0)
    window.workbench.switch_tab("pareto")
    refresh_header_status(window)
    assert page.fine_check_button.isEnabled() and page.start_button.isEnabled() and page.resume_button.isEnabled()

    # Start single-point fine check -> C2 disables start, resume, mode, fine_check, load, export; hides pause.
    page.run_single_fine_check()
    try:
        refresh_header_status(window)
        assert len(submitted) == 1
        assert not page.start_button.isEnabled()
        assert not page.resume_button.isEnabled()
        assert not page.mode_selector.isEnabled()
        assert not page.fine_check_button.isEnabled()
        assert not page.parametric_load_button.isEnabled()
        assert not page.export_pareto_button.isEnabled()
        assert page.pause_button.isHidden() and not page.cancel_button.isHidden()
        assert page.has_active_job_for_dir(study_dir)

        # Attempt second fine check on same study dir -> blocked, zero extra submissions.
        page.run_single_fine_check()
        assert len(submitted) == 1
    finally:
        if submitted and not page.is_idle():
            page._job_state(submitted[0][0], {"state": "cancelled", "error": None, "outputs": {}})
    assert page.is_idle() and page.start_button.isEnabled() and page.resume_button.isEnabled()
    rep_paused = deepcopy(rep)
    rep_paused["status"] = "paused"
    page.show_pareto(rep_paused)
    page.select_design(0)
    assert not page.fine_check_button.isEnabled()
    page.run_single_fine_check()
    assert len(submitted) == 1


def test_load_parametric_design_populates_3d_single_run_and_clears_old(window, tmp_path, monkeypatch):
    from tm1.applications.gui.ui.window_config import config_from_window
    from tm1.preprocess import api as preprocess_api
    from tests.python.gui_workbench_support import _result

    page = window.optimization
    page.set_optimization_mode("parametric")
    study_dir = tmp_path / "study_load"
    study_dir.mkdir()
    rep = _parametric_report(
        n_conditions=2, has_q_min=True, recommendation_track="exploration",
        fine_checks={
            "0": {
                "design_index": 0, "point_verification_status": "passed_exploration",
                "fine_constraint_checks": {
                    "C1": {"Q_W": 68500.0, "dP_A_Pa": 18200.0, "dP_B_Pa": 9100.0},
                    "C2": {"Q_W": 71000.0, "dP_A_Pa": 21000.0, "dP_B_Pa": 10500.0},
                },
                "rounding": {"applied": True, "analytic_feasible": True, "rounded_x_decision": [6.1, 0.4]},
            }
        },
    )
    rep["history"][0]["fine_batch"] = {
        "status": "completed",
        "conditions": [
            {"condition_id": "C1", "status": "completed"},
            {"condition_id": "C2", "status": "completed"},
        ],
    }

    # Build a valid 3D loaded config with fixed_port_x_cells and different envelope/flows/cell params.
    base_cfg = config_from_window(window, strict=True)
    loaded_dict = base_cfg.to_dict()
    loaded_dict["zones"]["enabled"] = False
    loaded_dict["geometry"]["L_dom_m"] = 0.24
    loaded_dict["geometry"]["H_dom_m"] = 0.06
    loaded_dict["geometry"]["Lz_m"] = 0.05
    loaded_dict["geometry"]["L_cell_mm"] = 6.1
    loaded_dict["geometry"]["t_wall_mm"] = 0.4
    loaded_dict["solver"]["Nx"] = 48
    loaded_dict["solver"]["Ny"] = 22
    loaded_dict["solver"]["Nz"] = 10
    loaded_dict["flags"]["port_wall_refine"] = False
    loaded_dict["flags"]["fixed_port_x_cells"] = [2, 11, 22, 11, 2]
    loaded_dict["flags"]["temp_unit"] = "K"
    loaded_dict["bc_A"]["uniform_inlet_2d"] = False
    loaded_dict["bc_B"]["uniform_inlet_2d"] = False
    loaded_dict["fluid_A"]["T_in_K"] = 435.0
    loaded_dict["fluid_A"]["P_in_Pa"] = 185000.0
    loaded_dict["fluid_A"]["mass_flow_kg_s"] = 0.04
    loaded_dict["fluid_B"]["T_in_K"] = 305.0
    loaded_dict["fluid_B"]["P_in_Pa"] = 140000.0
    loaded_dict["fluid_B"]["mass_flow_kg_s"] = 0.16

    prep_calls: list[Any] = []
    monkeypatch.setattr(preprocess_api, "prepare_case", lambda *a, **kw: prep_calls.append((a, kw)))
    queries: list[tuple[str, dict[str, Any]]] = []
    tabs: list[str] = []
    monkeypatch.setattr(window.workbench, "switch_tab", lambda tab, **kw: tabs.append(tab))

    def _fake_query(route, args, on_ok, on_error=None, **_kw):
        queries.append((route, deepcopy(args)))
        Catalog().validate("optimization.load_design", "params", args)
        res = {
            "config": deepcopy(loaded_dict),
            "condition_id": args["condition_id"],
            "grid": args["grid"],
            "design_variant": "rounded",
            "rounding_applied": True,
            "low_re_heat_share": {"A": 0.012, "B": 0.145},
            "point_verification_status": "passed_exploration",
            "recommendation_track": "exploration",
            "verification_coverage": "partial",
            "is_recommended": True,
            "is_verified_pareto": True,
            "is_coarse_pareto": True,
            "is_formal_coarse_pareto": False,
        }
        on_ok(res)

    monkeypatch.setattr(window, "_form_query", _fake_query)
    # Seed stale single-run result and °C display unit to confirm load clears stale result and switches to K.
    if window._temp_unit != "C":
        window._toggle_temp_unit()
    assert window._temp_unit == "C"
    window.cache.set_result("3d", _result("3d"))
    assert window.cache.has_any_results()

    page.last_output_dir = study_dir
    page.show_pareto(rep)
    page.select_design(0)
    assert page.parametric_grid_combo.currentData() == "fine"
    page.parametric_cond_combo.setCurrentIndex(page.parametric_cond_combo.findData("C2"))
    page.load_selected()

    assert len(queries) == 1
    assert queries[0][0] == "optimization.load_design"
    assert queries[0][1]["condition_id"] == "C2" and queries[0][1]["grid"] == "fine"
    assert queries[0][1]["design_index"] == 0
    assert not window.cache.has_any_results()
    assert tabs[-1] == "layout"
    cfg_after = config_from_window(window, strict=True)
    assert cfg_after.is_3d and not cfg_after.zones.enabled
    assert (cfg_after.geometry.L_dom_m, cfg_after.geometry.L_cell_mm, cfg_after.geometry.t_wall_mm) == (0.24, 6.1, 0.4)
    assert (cfg_after.solver.Nx, cfg_after.solver.Ny, cfg_after.solver.Nz) == (48, 22, 10)
    assert list(cfg_after.flags.fixed_port_x_cells) == [2, 11, 22, 11, 2]
    assert cfg_after.fluid_A.mass_flow_kg_s == 0.04 and cfg_after.fluid_B.mass_flow_kg_s == 0.16
    # R1-L3: explicitly verify the two known GUI-derivation / display differences and 3D-relevant equality.
    after_d = cfg_after.to_dict()
    expected_d = deepcopy(loaded_dict)
    assert window._temp_unit == "K" and after_d["flags"]["temp_unit"] == "K"
    assert after_d["fluid_A"]["T_in_K"] == 435.0 and after_d["fluid_B"]["T_in_K"] == 305.0
    assert expected_d["bc_A"]["uniform_inlet_2d"] is False and after_d["bc_A"]["uniform_inlet_2d"] is True
    assert expected_d["bc_B"]["uniform_inlet_2d"] is False and after_d["bc_B"]["uniform_inlet_2d"] is True
    for side in ("bc_A", "bc_B"):
        expected_d[side].pop("uniform_inlet_2d", None)
        after_d[side].pop("uniform_inlet_2d", None)
    assert after_d == expected_d
    assert prep_calls == []

    # Pending design without fine batch must lock grid combo to coarse only.
    rep_pending = deepcopy(rep)
    rep_pending["history"][0]["point_verification_status"] = "pending_fine_check"
    rep_pending["history"][0].pop("fine_batch", None)
    rep_pending["fine_checks"] = {}
    page.show_pareto(rep_pending)
    page.select_design(0)
    assert page.parametric_grid_combo.currentData() == "coarse"
    assert page.parametric_grid_combo.count() == 1


def test_parametric_export_uses_study_dir_and_raw_disk_report(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    from tm1.applications.optimization import pareto_io

    page = window.optimization
    page.set_optimization_mode("parametric")
    study_dir = tmp_path / "study_exp"
    study_dir.mkdir()
    raw_disk = _parametric_report(n_conditions=1, has_q_min=True, recommendation_track="exploration")
    raw_disk["recommendation_revision"] = 2
    (study_dir / "optimization.json").write_text(json.dumps(raw_disk), encoding="utf-8")

    # Simulate read_record() enrichment on in-memory report (condition_count, batch, fine_batch).
    in_mem = deepcopy(raw_disk)
    in_mem["condition_count"] = 1
    in_mem["history"][0]["batch"] = {"status": "completed", "conditions": []}
    in_mem["history"][0]["fine_batch"] = {"status": "completed", "conditions": []}

    export_calls: list[tuple[dict[str, Any], Path, Any]] = []

    def _spy_export(report_arg, target_arg, *, study_dir=None):
        export_calls.append((deepcopy(report_arg), Path(target_arg), study_dir))
        return {"n_usable": 1, "n_pareto": 1}

    monkeypatch.setattr(pareto_io, "export_pareto_data", _spy_export)
    out_xlsx = tmp_path / "out.xlsx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(out_xlsx), "Excel (*.xlsx)"))

    page.last_output_dir = study_dir
    page.show_pareto(in_mem)
    assert page.export_pareto_button.isEnabled()
    page.export_pareto_data()
    assert len(export_calls) == 1
    passed_rep, passed_target, passed_dir = export_calls[0]
    assert passed_rep == raw_disk and "condition_count" not in passed_rep and "batch" not in passed_rep["history"][0]
    assert passed_target == out_xlsx and Path(passed_dir) == study_dir

    # Stale revision on disk -> abort export without writing, reload latest record, emit warn notice.
    newer_disk = deepcopy(raw_disk)
    newer_disk["recommendation_revision"] = 5
    (study_dir / "optimization.json").write_text(json.dumps(newer_disk), encoding="utf-8")
    monkeypatch.setattr(panel, "read_record", lambda p: {"body": json.loads(Path(p).read_text(encoding="utf-8"))})
    export_calls.clear()
    page.export_pareto_data()
    assert export_calls == []
    assert page.report["recommendation_revision"] == 5
    assert "版本" in page.status.text() or "已重载" in page.status.text()


def test_quick_to_bo_passes_initial_values_only_without_converting_dt_or_hot_q(window, monkeypatch):
    from tm1.applications.design.cases import DesignCase
    from tm1.applications.design.sizing import Design
    from tm1.preprocess import api as preprocess_api

    page = window.optimization
    cfg_w = page.parametric_config
    prep_calls: list[Any] = []
    monkeypatch.setattr(preprocess_api, "prepare_case", lambda *a, **kw: prep_calls.append((a, kw)))
    # Shanghai preset has fluid A = air, fluid B = water.
    before_tin_a = window.le_TinA.text()
    design = Design(True, topo="Gyroid", l=6.8, t=0.45, arrangement="cross", s=0.12, height=0.10, Lx=0.25)
    params = {"rho_s": 8000.0, "arrangement": "cross"}

    # W2: fluid mismatch (hot=water, cold=air vs case A=air, B=water) MUST refuse before mutating widgets and name both pairs.
    bad_case = DesignCase(
        case=1, hot_fluid="water", T_in_h=360.0, P_in_h=200000.0, mdot_h=0.1,
        cold_fluid="air", T_in_c=300.0, P_in_c=120000.0, mdot_c=0.05,
        Q=None, dT=20.0, dPlim_h=0.05, dPlim_c=0.03,
    )
    qd = window.quick_design
    before_rows = [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows]
    qd.last_result = {"cases": {1: bad_case}, "case_list": [bad_case], "params": params, "all": [design], "feasible": [design]}
    qd._feasible_rows = [design]
    qd._selected_row = 0
    qd.transfer_to_parametric_bo()
    assert "water" in qd._qd_status.text() and "air" in qd._qd_status.text()
    assert [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows] == before_rows
    assert not page.is_parametric_mode()

    # Valid transfer for both dT_h_K and hot Q_kW cases: manual rows (case_signature=None), blank Q_min_W, initial_candidates emitted.
    for duty_kw in ({"Q": None, "dT": 35.0}, {"Q": 15000.0, "dT": None}):
        case_ok = DesignCase(
            case=1, hot_fluid="air", T_in_h=430.0, P_in_h=200000.0, mdot_h=0.08,
            cold_fluid="water", T_in_c=300.0, P_in_c=150000.0, mdot_c=0.12,
            dPlim_h=0.05, dPlim_c=0.02, **duty_kw,
        )
        qd.last_result = {"cases": {1: case_ok}, "case_list": [case_ok], "params": params, "all": [design], "feasible": [design]}
        qd._feasible_rows = [design]
        qd._selected_row = 0
        qd.transfer_to_parametric_bo()
        assert page.is_parametric_mode()
        assert len(cfg_w._cond_rows) == 1
        row_w = cfg_w._cond_rows[0]
        assert row_w.case_signature is None
        raw = row_w.to_raw_dict()
        assert raw["Q_min_W"] == ""
        assert not cfg_w.quick_seed_banner.isHidden()
        assert "未将" in cfg_w.quick_seed_label.text() and "Q_min" in cfg_w.quick_seed_label.text()
        args = cfg_w.build_study_arguments(page.capture_case())
        Catalog().validate("optimization.study", "args", dict(args, output_dir="out"))
        assert args["parametric_space"]["initial_candidates"] == [[6.8, 0.45]]
        assert args["parametric_requirements"]["has_q_min"] is False
        assert window.le_TinA.text() == before_tin_a
    assert prep_calls == []


def test_quick_to_bo_converts_dp_fractions_per_side_and_shows_both_units(window):
    from tm1.applications.design.cases import DesignCase
    from tm1.applications.design.sizing import Design

    page = window.optimization
    cfg_w = page.parametric_config
    qd = window.quick_design
    design = Design(True, topo="Gyroid", l=7.0, t=0.5, arrangement="cross", s=0.10, height=0.10, Lx=0.20)
    # P_in_h != P_in_c and dPlim_h != dPlim_c to catch any swapped-side or wrong-pressure conversion.
    c1 = DesignCase(
        case=1, hot_fluid="air", T_in_h=440.0, P_in_h=240000.0, mdot_h=0.06,
        cold_fluid="water", T_in_c=300.0, P_in_c=120000.0, mdot_c=0.10,
        Q=12000.0, dT=None, dPlim_h=0.04, dPlim_c=0.025,
    )
    c2 = DesignCase(
        case=2, hot_fluid="air", T_in_h=460.0, P_in_h=300000.0, mdot_h=0.09,
        cold_fluid="water", T_in_c=310.0, P_in_c=150000.0, mdot_c=0.14,
        Q=None, dT=25.0, dPlim_h=0.06, dPlim_c=0.0,  # X1: non-positive dPlim_c must stay blank, never invented
    )
    qd.last_result = {"cases": {1: c1, 2: c2}, "case_list": [c1, c2], "params": {"rho_s": 7900.0, "arrangement": "cross"}, "all": [design], "feasible": [design]}
    qd._feasible_rows = [design]
    qd._selected_row = 0
    qd.transfer_to_parametric_bo()

    assert len(cfg_w._cond_rows) == 2
    r1 = cfg_w._cond_rows[0].to_raw_dict()
    r2 = cfg_w._cond_rows[1].to_raw_dict()
    assert float(r1["dP_A_max_Pa"]) == pytest.approx(0.04 * 240000.0)
    assert float(r1["dP_B_max_Pa"]) == pytest.approx(0.025 * 120000.0)
    assert float(r2["dP_A_max_Pa"]) == pytest.approx(0.06 * 300000.0)
    assert r2["dP_B_max_Pa"] == ""  # X1: never invent missing/non-positive dP limit
    banner = cfg_w.quick_seed_label.text()
    assert "4%" in banner and "9600 Pa" in banner
    assert "2.5%" in banner and "3000 Pa" in banner
    assert "6%" in banner and "18000 Pa" in banner


def test_r2_h1_quick_to_bo_duplicate_case_ids_rejected_via_record_reader(window, tmp_path):
    """R1-H1 + V1: preserve full ordered case_list through real record reader and reject duplicate case IDs."""
    from tm1.applications.design import record
    from tm1.applications.design.cases import load_cases
    from tm1.applications.design.sizing import Design

    page = window.optimization
    cfg_w = page.parametric_config
    qd = window.quick_design
    design = Design(
        True, topo="Gyroid", l=6.8, t=0.45, arrangement="cross", s=0.10, height=0.10, Lx=0.20,
        V=0.002, weight=2.0, dP_hot_max=0.02, dP_cold_max=0.01, Re_hot_max=1000.0, Re_cold_max=200.0, percase=[],
    )
    header = "case,hot_fluid,T_in_h_K,P_in_h_kPa,mdot_h,cold_fluid,T_in_c_K,P_in_c_kPa,mdot_c,dT_h_K,dPlim_h,dPlim_c\n"
    dup_csv = tmp_path / "dup_cases.csv"
    dup_csv.write_text(
        header
        + "1,air,430,200,0.08,water,300,150,0.12,25,0.05,0.02\n"
        + "1,air,450,210,0.09,water,305,160,0.13,30,0.04,0.03\n",
        encoding="utf-8",
    )
    dup_cases = load_cases(dup_csv)
    assert len(dup_cases) == 2 and [c.case for c in dup_cases] == [1, 1]

    rec_dup = tmp_path / "dup" / record.FILE_NAME
    rec_dup.parent.mkdir()
    record.write(
        rec_dup, cases_file=str(dup_csv), cases=dup_cases,
        options={"mode": "fixed", "arrangement": "cross", "rho_s": 7900.0, "df_mode": "cfd_smooth"},
        designs=[design], termination_reason="completed", elapsed_s=0.1,
        provenance={"status": "not_recorded", "reason": "test"},
    )
    qd._params = {"rho_s": 7900.0, "arrangement": "cross"}
    res_dup = qd._read_result(rec_dup)
    assert len(res_dup["case_list"]) == 2
    qd._show_result(res_dup)
    qd._select_feasible_row(0)

    before_rows = [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows]
    qd.transfer_to_parametric_bo()
    assert not page.is_parametric_mode()
    assert [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows] == before_rows
    assert "无法转入参数优化" in qd._qd_status.text()

    # Control: distinct case IDs 1, 2 pass through the same record reader and create 2 ordered rows.
    ok_csv = tmp_path / "ok_cases.csv"
    ok_csv.write_text(
        header
        + "1,air,430,200,0.08,water,300,150,0.12,25,0.05,0.02\n"
        + "2,air,450,210,0.09,water,305,160,0.13,30,0.04,0.03\n",
        encoding="utf-8",
    )
    rec_ok = tmp_path / "ok" / record.FILE_NAME
    rec_ok.parent.mkdir()
    record.write(
        rec_ok, cases_file=str(ok_csv), cases=load_cases(ok_csv),
        options={"mode": "fixed", "arrangement": "cross", "rho_s": 7900.0, "df_mode": "cfd_smooth"},
        designs=[design], termination_reason="completed", elapsed_s=0.1,
        provenance={"status": "not_recorded", "reason": "test"},
    )
    res_ok = qd._read_result(rec_ok)
    assert [c.case for c in res_ok["case_list"]] == [1, 2]
    qd._show_result(res_ok)
    qd._select_feasible_row(0)
    qd.transfer_to_parametric_bo()
    assert page.is_parametric_mode()
    assert [r.to_raw_dict()["condition_id"] for r in cfg_w._cond_rows] == ["C1", "C2"]

    # V1: no fallback to cases.values() when case_list is empty/missing.
    page.set_optimization_mode("continuous")
    qd.last_result = {**res_ok, "case_list": []}
    qd._select_feasible_row(0)
    assert not qd.to_parametric_bo_btn.isEnabled()
    qd.transfer_to_parametric_bo()
    assert not page.is_parametric_mode()


def test_r2_h2_quick_to_bo_preserves_m_max_and_v_max(window):
    """R1-H2: Quick Design handoff must never clear user-entered M_max or V_max."""
    from tm1.applications.design.cases import DesignCase
    from tm1.applications.design.sizing import Design

    page = window.optimization
    cfg_w = page.parametric_config
    qd = window.quick_design
    cfg_w.m_max_edit.setText("2.5")
    cfg_w.v_max_edit.setText("0.004")

    design = Design(True, topo="Gyroid", l=6.8, t=0.45, arrangement="cross", s=0.10, height=0.10, Lx=0.20)
    case_ok = DesignCase(
        case=1, hot_fluid="air", T_in_h=430.0, P_in_h=200000.0, mdot_h=0.08,
        cold_fluid="water", T_in_c=300.0, P_in_c=150000.0, mdot_c=0.12,
        Q=None, dT=25.0, dPlim_h=0.05, dPlim_c=0.02,
    )
    qd.last_result = {"cases": {1: case_ok}, "case_list": [case_ok], "params": {"rho_s": 7900.0, "arrangement": "cross"}, "all": [design], "feasible": [design]}
    qd._feasible_rows = [design]
    qd._selected_row = 0
    qd.transfer_to_parametric_bo()

    assert page.is_parametric_mode()
    assert cfg_w.m_max_edit.text() == "2.5"
    assert cfg_w.v_max_edit.text() == "0.004"
    args = cfg_w.build_study_arguments(page.capture_case())
    assert args["parametric_requirements"]["M_max_kg"] == pytest.approx(2.5)
    assert args["parametric_requirements"]["V_max_m3"] == pytest.approx(0.004)


def test_r2_h3_quick_to_bo_keeps_compatible_port_template_and_refuses_grid_conflict(window, monkeypatch):
    """R1-H3 + V2: keep compatible port_template; refuse grid/arrangement conflict before mutating widgets, 0 prepare_case."""
    from tm1.applications.design.cases import DesignCase
    from tm1.applications.design.sizing import Design
    from tm1.preprocess import api as preprocess_api

    page = window.optimization
    cfg_w = page.parametric_config
    qd = window.quick_design
    prep_calls: list[Any] = []
    monkeypatch.setattr(preprocess_api, "prepare_case", lambda *a, **kw: prep_calls.append((a, kw)))

    design_cross = Design(True, topo="Gyroid", l=6.8, t=0.45, arrangement="cross", s=0.10, height=0.10, Lx=0.20)
    case_ok = DesignCase(
        case=1, hot_fluid="air", T_in_h=430.0, P_in_h=200000.0, mdot_h=0.08,
        cold_fluid="water", T_in_c=300.0, P_in_c=150000.0, mdot_c=0.12,
        Q=None, dT=25.0, dPlim_h=0.05, dPlim_c=0.02,
    )

    # 1. Fixed port grid + compatible shanghai_staggered -> preserves shanghai_staggered (does NOT reset to full_open).
    window.case_files._set_study_grid([2, 11, 22, 11, 2])
    window.combo_grid.setCurrentIndex(2)
    window.le_Nx.setText("48")
    cfg_w.port_template.setCurrentIndex(cfg_w.port_template.findData("shanghai_staggered"))
    qd.last_result = {"cases": {1: case_ok}, "case_list": [case_ok], "params": {"rho_s": 7900.0, "arrangement": "cross"}, "all": [design_cross], "feasible": [design_cross]}
    qd._feasible_rows = [design_cross]
    qd._selected_row = 0
    qd.transfer_to_parametric_bo()
    assert page.is_parametric_mode()
    assert cfg_w.port_template.currentData() == "shanghai_staggered"

    # 2. Fixed port grid + incompatible full_open -> refused by public backend check BEFORE mutating widgets.
    page.set_optimization_mode("continuous")
    cfg_w.port_template.setCurrentIndex(cfg_w.port_template.findData("full_open"))
    cfg_w.clear_quick_seed()
    before_rows = [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows]
    before_dens = cfg_w.solid_density.text()
    qd.last_result = {"cases": {1: case_ok}, "case_list": [case_ok], "params": {"rho_s": 8123.0, "arrangement": "cross"}, "all": [design_cross], "feasible": [design_cross]}
    qd.transfer_to_parametric_bo()
    assert not page.is_parametric_mode()
    assert cfg_w.port_template.currentData() == "full_open"
    assert cfg_w.solid_density.text() == before_dens
    assert [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows] == before_rows
    assert cfg_w.quick_seed_banner.isHidden()
    assert "无法转入参数优化" in qd._qd_status.text()

    # 3. shanghai_staggered + Quick counterflow -> refused BEFORE mutating widgets.
    cfg_w.port_template.setCurrentIndex(cfg_w.port_template.findData("shanghai_staggered"))
    design_counter = Design(True, topo="Gyroid", l=6.8, t=0.45, arrangement="counter", s=0.10, height=0.10, Lx=0.20)
    qd.last_result = {"cases": {1: case_ok}, "case_list": [case_ok], "params": {"rho_s": 8123.0, "arrangement": "counter"}, "all": [design_counter], "feasible": [design_counter]}
    qd.transfer_to_parametric_bo()
    assert not page.is_parametric_mode()
    assert cfg_w.port_template.currentData() == "shanghai_staggered"
    assert cfg_w.arrangement.currentData() == "cross"
    assert "无法转入参数优化" in qd._qd_status.text()
    assert prep_calls == []


def test_r2_h4_d1_export_restored_after_early_cancel_and_validation_failure(window, tmp_path, monkeypatch):
    """R1-H4: D1 Pareto export button and menu action must re-enable after early cancel and start-validation failure."""
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    warnings: list[Any] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: warnings.append(a))
    page = window.optimization
    page.set_optimization_mode("continuous")
    window.workbench.switch_tab("pareto")
    d1_report = {
        "schema_version": 1,
        "status": "completed",
        "termination_reason": "completed",
        "stage": "finished",
        "method": "qlognehvi",
        "dimension": 3,
        "design_budget": 1,
        "n_evaluated": 1,
        "n_usable": 1,
        "n_failed": 0,
        "n_feasible": 1,
        "n_pareto": 1,
        "pareto_indices": [0],
        "baseline": {"status": "completed", "objectives": {"heat_gain_percent": 0.0, "pressure_ratio": 1.0}},
        "conditions": [{"condition_id": "C1"}],
        "history": [
            {
                "index": 0, "phase": "initial", "status": "completed", "feasible": True,
                "directory": "design_0000",
                "objectives": {"heat_gain_percent": 8.5, "pressure_ratio": 0.92},
                "metrics": {"heat_gain_percent": 8.5, "pressure_ratio": 0.92},
            }
        ],
    }
    page.last_output_dir = tmp_path
    page.show_pareto(d1_report)
    page._sync_export_menu_action()
    assert page.export_pareto_button.isEnabled()
    assert page._act_export_pareto.isEnabled()

    # 1. Early cancel before any report output -> busy ends -> D1 export restored.
    submitted: list[str] = []
    monkeypatch.setattr(window.worker_link, "submit_job", lambda k, _r, _a, _c: submitted.append(k))
    page.start()
    assert len(submitted) == 1 and not page.export_pareto_button.isEnabled()
    page._job_state(submitted[0], {"state": "cancelled", "error": None, "outputs": {}})
    page._sync_export_menu_action()
    assert page.is_idle()
    assert page.export_pareto_button.isEnabled()
    assert page._act_export_pareto.isEnabled()

    # 2. Start validation failure (empty Nx) -> busy ends -> D1 export restored and menu action exports CSV.
    old_nx = window.le_Nx.text()
    window.le_Nx.setText("")
    try:
        page.start()
    finally:
        window.le_Nx.setText(old_nx)
    page._sync_export_menu_action()
    assert page.is_idle()
    assert page.export_pareto_button.isEnabled()
    assert page._act_export_pareto.isEnabled()

    out_csv = tmp_path / "d1_export.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(out_csv), "CSV (*.csv)"))
    page._act_export_pareto.trigger()
    assert warnings == []
    assert out_csv.is_file() and out_csv.stat().st_size > 0


def test_r2_m1_l1_fine_check_errors_and_failed_reload_reset_header_and_keep_old_report(window, tmp_path, monkeypatch):
    """R1-M1 & R1-L1: fine-check errors and failed reloads reset header status, keep old report, and skip success toast."""
    page = window.optimization
    page.set_optimization_mode("parametric")
    study_dir = tmp_path / "study_err"
    study_dir.mkdir()
    rep = _parametric_report(n_conditions=1, has_q_min=True, recommendation_track="not_final_checked", fine_checks={})
    rep["history"][0]["point_verification_status"] = "pending_fine_check"
    rep["recommendation_revision"] = 3
    rep["recommended_indices"] = []
    rep["verified_pareto_indices"] = []
    rep["coarse_pareto_indices"] = [0]
    (study_dir / "optimization.json").write_text(json.dumps(rep), encoding="utf-8")

    page.last_output_dir = study_dir
    page.show_pareto(rep)
    page.select_design(0)

    toasts: list[tuple[str, str]] = []
    monkeypatch.setattr(window.dialogs, "notify", lambda msg, kind="info", **_kw: toasts.append((kind, str(msg))))

    # 1. Sync submit_job failure resets header status from "细网复核中…" to err.
    monkeypatch.setattr(window.worker_link, "submit_job", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("worker down")))
    page.run_single_fine_check()
    assert page.is_idle() and page.stack.currentIndex() == 2
    assert page.status_badge_spec()[0] == "err" and "细网复核中" not in page.status_badge_spec()[1]
    assert page.report["recommendation_revision"] == 3

    # 2. Worker failed terminal resets header status to err and keeps old report.
    submitted: list[str] = []
    monkeypatch.setattr(window.worker_link, "submit_job", lambda k, _r, _a, _c: submitted.append(k))
    page.run_single_fine_check()
    assert page.status_badge_spec() == ("run", "细网复核中…")
    page._job_state(submitted[-1], {"state": "failed", "error": {"message": "solver boom", "details": {}}, "outputs": {}})
    assert page.is_idle() and page.stack.currentIndex() == 2
    assert page.status_badge_spec()[0] == "err" and "细网复核中" not in page.status_badge_spec()[1]
    assert page.report["recommendation_revision"] == 3

    # 3. Completed fine check with unreadable record resets header status to err and keeps old report.
    monkeypatch.setattr(panel, "read_record", lambda _p: (_ for _ in ()).throw(ValueError("corrupt json")))
    page.run_single_fine_check()
    page._job_state(submitted[-1], {"state": "completed", "error": None, "outputs": {"report": str(study_dir / "optimization.json")}})
    assert page.is_idle() and page.stack.currentIndex() == 2
    assert page.status_badge_spec()[0] == "err" and "细网复核中" not in page.status_badge_spec()[1]
    assert page.report["recommendation_revision"] == 3

    # 4. Stale fine check when reload fails: keeps old revision, emits error (no "已重载最新记录" toast).
    toasts.clear()
    page.run_single_fine_check()
    page._job_state(submitted[-1], {
        "state": "failed",
        "error": {"code": "optimization.stale_recommendation", "message": "stale", "details": {}},
        "outputs": {},
    })
    assert page.is_idle() and page.report["recommendation_revision"] == 3
    assert page.status_badge_spec()[0] == "err"
    assert not any("已重载最新记录" in msg for _, msg in toasts)
    assert any(k == "error" for k, _ in toasts)

    # 5. Stale export when reload fails: aborts export, keeps old revision, emits error (no "已重载最新结果" toast).
    newer = deepcopy(rep)
    newer["recommendation_revision"] = 9
    (study_dir / "optimization.json").write_text(json.dumps(newer), encoding="utf-8")
    toasts.clear()
    page.export_pareto_data()
    assert page.report["recommendation_revision"] == 3
    assert page.status_badge_spec()[0] == "err"
    assert not any("已重载最新结果" in msg for _, msg in toasts)
    assert any(k == "error" for k, _ in toasts)


def test_r2_m2_quick_to_bo_banner_widgets_and_request_share_exact_bounds(window):
    """R1-M2: Quick->BO banner text, 2-decimal spinboxes, and submitted bounds must match identically and contain seed."""
    from tm1.applications.design.cases import DesignCase
    from tm1.applications.design.sizing import Design

    page = window.optimization
    cfg_w = page.parametric_config
    qd = window.quick_design
    design = Design(True, topo="Gyroid", l=6.8234, t=0.4567, arrangement="cross", s=0.10, height=0.10, Lx=0.20)
    case_ok = DesignCase(
        case=1, hot_fluid="air", T_in_h=430.0, P_in_h=200000.0, mdot_h=0.08,
        cold_fluid="water", T_in_c=300.0, P_in_c=150000.0, mdot_c=0.12,
        Q=None, dT=25.0, dPlim_h=0.05, dPlim_c=0.02,
    )
    qd.last_result = {"cases": {1: case_ok}, "case_list": [case_ok], "params": {"rho_s": 7900.0, "arrangement": "cross"}, "all": [design], "feasible": [design]}
    qd._feasible_rows = [design]
    qd._selected_row = 0
    qd.transfer_to_parametric_bo()

    l_lo, l_hi = cfg_w.var_bounds["L_cell_mm"][0].value(), cfg_w.var_bounds["L_cell_mm"][1].value()
    t_lo, t_hi = cfg_w.var_bounds["t_wall_mm"][0].value(), cfg_w.var_bounds["t_wall_mm"][1].value()
    assert (l_lo, l_hi) == (5.82, 7.83)
    assert (t_lo, t_hi) == (0.35, 0.56)
    banner = cfg_w.quick_seed_label.text()
    assert "L [5.82, 7.83] mm" in banner and "t [0.35, 0.56] mm" in banner
    args = cfg_w.build_study_arguments(page.capture_case())
    assert args["parametric_space"]["bounds"] == [[5.82, 7.83], [0.35, 0.56]]
    assert args["parametric_space"]["initial_candidates"] == [[6.8234, 0.4567]]


def test_r2_m3_same_prefix_condition_ids_distinguishable_and_combo_tooltip_set(window):
    """R1-M3: same-prefix long condition IDs stay distinguishable in combo, tooltip shows full ID, drawer fits 1280x720."""
    from PySide6.QtWidgets import QApplication, QScrollArea

    page = window.optimization
    page.set_optimization_mode("parametric")
    id_cold = "Shanghai@2026@InletGroup@cold"
    id_hot = "Shanghai@2026@InletGroup@hot"
    rep = _parametric_report(n_conditions=2, has_q_min=True, recommendation_track="exploration")
    rep["conditions"][0]["condition_id"] = id_cold
    rep["conditions"][1]["condition_id"] = id_hot
    rep["parametric_requirements"]["conditions"] = {
        id_cold: rep["parametric_requirements"]["conditions"]["C1"],
        id_hot: rep["parametric_requirements"]["conditions"]["C2"],
    }
    page.show_pareto(rep)
    page.select_design(0)

    cb = page.parametric_cond_combo
    assert cb.count() == 2
    assert cb.itemText(0) != cb.itemText(1)
    assert cb.itemData(0) == id_cold and cb.itemData(1) == id_hot
    assert cb.toolTip() == id_cold
    cb.setCurrentIndex(1)
    assert cb.toolTip() == id_hot

    orig_size = window.size()
    window.show()
    try:
        window.resize(1280, 720)
        window.workbench.switch_tab("pareto")
        window.appearance.select_drawer_tab("opt", 1, open_drawer=True)
        QApplication.processEvents()
        scroll = next(
            s for s in window.inspector_drawer.findChildren(QScrollArea)
            if s.isAncestorOf(page._selected_drawer_body)
        )
        assert scroll.horizontalScrollBar().maximum() == 0
        assert page._selected_drawer_body.width() <= scroll.viewport().width()
    finally:
        window.resize(orig_size)
        window.hide()


def test_r2_l2_fine_grid_requires_completed_fine_batch_no_inference(window):
    """R1-L2: fine grid selector requires a completed fine_batch entry; no fallback inference from fine_constraint_checks."""
    from tm1.applications.gui.ui.parametric_opt_state import has_completed_fine_grid

    page = window.optimization
    page.set_optimization_mode("parametric")
    rep = _parametric_report(
        n_conditions=2, has_q_min=True, recommendation_track="exploration",
        fine_checks={
            "0": {
                "design_index": 0, "point_verification_status": "passed_exploration",
                "fine_constraint_checks": {
                    "C1": {"Q_W": 68500.0, "dP_A_Pa": 18200.0, "dP_B_Pa": 9100.0},
                    "C2": {"Q_W": 71000.0, "dP_A_Pa": 21000.0, "dP_B_Pa": 10500.0},
                },
                "rounding": {"applied": True, "analytic_feasible": True, "rounded_x_decision": [6.1, 0.4]},
            }
        },
    )
    rep["history"][0].pop("fine_batch", None)
    assert not has_completed_fine_grid(rep, rep["history"][0], "C1")
    page.show_pareto(rep)
    page.select_design(0)
    assert page.parametric_grid_combo.count() == 1
    assert page.parametric_grid_combo.currentData() == "coarse"

    # With fine_batch having C1 completed and C2 failed -> only C1 unlocks fine grid.
    rep["history"][0]["fine_batch"] = {
        "status": "failed",
        "conditions": [
            {"condition_id": "C1", "status": "completed"},
            {"condition_id": "C2", "status": "failed"},
        ],
    }
    assert has_completed_fine_grid(rep, rep["history"][0], "C1")
    assert not has_completed_fine_grid(rep, rep["history"][0], "C2")
    page.show_pareto(rep)
    page.select_design(0)
    page.parametric_cond_combo.setCurrentIndex(page.parametric_cond_combo.findData("C1"))
    assert page.parametric_grid_combo.currentData() == "fine"
    page.parametric_cond_combo.setCurrentIndex(page.parametric_cond_combo.findData("C2"))
    assert page.parametric_grid_combo.count() == 1 and page.parametric_grid_combo.currentData() == "coarse"


def test_r3_h1_d1_export_restored_when_coord_export_finishes_after_start_failure_or_cancel(window, tmp_path, monkeypatch):
    """R2-H1: re-sync D1 export eligibility when last coordinate export ends after overlapping start failure or cancel."""
    import csv
    from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

    warnings: list[Any] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **kw: warnings.append(a))
    page = window.optimization
    page.set_optimization_mode("continuous")
    window.workbench.switch_tab("pareto")
    d1_report = {
        "schema_version": 1, "status": "completed", "termination_reason": "completed", "stage": "finished",
        "method": "qlognehvi", "dimension": 3, "design_budget": 1, "n_evaluated": 1, "n_usable": 1,
        "n_failed": 0, "n_feasible": 1, "n_pareto": 1, "pareto_indices": [0],
        "baseline": {"status": "completed", "objectives": {"heat_gain_percent": 0.0, "pressure_ratio": 1.0}},
        "conditions": [{"condition_id": "C1"}],
        "history": [{
            "index": 0, "phase": "initial", "status": "completed", "feasible": True, "directory": "design_0000",
            "objectives": {"heat_gain_percent": 8.5, "pressure_ratio": 0.92},
            "metrics": {"heat_gain_percent": 8.5, "pressure_ratio": 0.92},
        }],
    }
    page.last_output_dir = tmp_path
    page.show_pareto(d1_report)
    page._sync_export_menu_action()
    assert page.export_pareto_button.isEnabled() and page._act_export_pareto.isEnabled()

    # 1. Start-validation failure (empty Nx) while coordinate export is running, then coordinate export finishes.
    page._exports["exp-val"] = 0
    old_nx = window.le_Nx.text()
    window.le_Nx.setText("")
    try:
        page.start()
    finally:
        window.le_Nx.setText(old_nx)
    assert not page.export_pareto_button.isEnabled()
    page._job_state("exp-val", {"state": "completed", "error": None, "outputs": {"directory": str(tmp_path)}})
    page._sync_export_menu_action()
    assert page.is_idle() and page.export_pareto_button.isEnabled() and page._act_export_pareto.isEnabled()
    csv1 = tmp_path / "after_val_fail.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(csv1), "CSV (*.csv)"))
    page._act_export_pareto.trigger()
    assert warnings == [] and csv1.is_file()
    with csv1.open("r", encoding="utf-8-sig", newline="") as f:
        rows1 = list(csv.DictReader(f))
    assert len(rows1) == 1 and rows1[0]["design_id"] == "0" and float(rows1[0]["heat_gain_percent"]) == pytest.approx(8.5)

    # 2. Early cancel while coordinate export is running, then coordinate export finishes.
    submitted: list[str] = []
    monkeypatch.setattr(window.worker_link, "submit_job", lambda k, _r, _a, _c: submitted.append(k))
    page._exports["exp-can"] = 0
    page.start()
    assert len(submitted) == 1 and not page.export_pareto_button.isEnabled()
    page._job_state(submitted[0], {"state": "cancelled", "error": None, "outputs": {}})
    assert not page.export_pareto_button.isEnabled()  # coordinate export still active
    page._job_state("exp-can", {"state": "completed", "error": None, "outputs": {"directory": str(tmp_path)}})
    page._sync_export_menu_action()
    assert page.is_idle() and page.export_pareto_button.isEnabled() and page._act_export_pareto.isEnabled()
    csv2 = tmp_path / "after_cancel.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(csv2), "CSV (*.csv)"))
    page._act_export_pareto.trigger()
    assert warnings == [] and csv2.is_file()
    with csv2.open("r", encoding="utf-8-sig", newline="") as f:
        rows2 = list(csv.DictReader(f))
    assert len(rows2) == 1 and rows2[0]["design_id"] == "0" and float(rows2[0]["pressure_ratio"]) == pytest.approx(0.92)

    # 3. Coordinate export finishing while a search is still active MUST keep export disabled.
    page._exports["exp-busy"] = 0
    page.start()
    assert len(submitted) == 2
    page._job_state("exp-busy", {"state": "completed", "error": None, "outputs": {"directory": str(tmp_path)}})
    assert not page.export_pareto_button.isEnabled()
    page._job_state(submitted[1], {"state": "cancelled", "error": None, "outputs": {}})
    assert page.export_pareto_button.isEnabled()

    # 4. export_geometry submit-exception branch re-syncs export eligibility if button was disabled.
    page.select_design(0)
    page.export_pareto_button.setEnabled(False)
    monkeypatch.setattr(QDialog, "exec", lambda _self: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **kw: str(tmp_path))
    monkeypatch.setattr(window.worker_link, "submit_job", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("submit down")))
    page.export_geometry()
    assert not page._exports and page.export_pareto_button.isEnabled()

    # 5. Report with zero completed points keeps export disabled even after coordinate export ends.
    empty_d1 = deepcopy(d1_report)
    empty_d1["n_usable"] = 0
    empty_d1["n_pareto"] = 0
    empty_d1["pareto_indices"] = []
    empty_d1["history"][0]["status"] = "failed"
    page.show_pareto(empty_d1)
    page._exports["exp-empty"] = 0
    page._job_state("exp-empty", {"state": "completed", "error": None, "outputs": {"directory": str(tmp_path)}})
    assert not page.export_pareto_button.isEnabled()


def test_r3_m1_four_grouped_long_condition_ids_stay_strictly_unique(window):
    """R2-M1: four long condition IDs in two clashing pairs must produce four distinct combo labels and full tooltips."""
    from PySide6.QtCore import Qt

    page = window.optimization
    page.set_optimization_mode("parametric")
    cids = [
        "Shanghai@A001@InletGroup@cold",
        "Shanghai@A002@InletGroup@cold",
        "Shanghai@B001@InletGroup@cold",
        "Shanghai@B002@InletGroup@cold",
    ]
    rep = _parametric_report(n_conditions=2, has_q_min=True, recommendation_track="exploration")
    base_cond = deepcopy(rep["conditions"][0])
    base_lim = deepcopy(rep["parametric_requirements"]["conditions"]["C1"])
    rep["conditions"] = [dict(base_cond, condition_id=cid) for cid in cids]
    rep["parametric_requirements"]["conditions"] = {cid: deepcopy(base_lim) for cid in cids}
    page.show_pareto(rep)
    page.select_design(0)

    cb = page.parametric_cond_combo
    assert cb.count() == 4
    labels = [cb.itemText(i) for i in range(4)]
    assert len(set(labels)) == 4, f"expected 4 distinct labels, got {labels!r}"
    assert all(len(lbl) <= 22 for lbl in labels)
    for i, cid in enumerate(cids):
        assert cb.itemData(i) == cid
        assert cb.itemData(i, Qt.ItemDataRole.ToolTipRole) == cid
        cb.setCurrentIndex(i)
        assert cb.toolTip() == cid


def test_r3_l1_quick_to_bo_2d_case_uses_general_prefix_not_port_template(window):
    """R2-L1: non-port build_parametric_space failures (e.g. 2D case) use general prefix, not port-template mismatch."""
    from tm1.applications.design.cases import DesignCase
    from tm1.applications.design.sizing import Design

    page = window.optimization
    cfg_w = page.parametric_config
    qd = window.quick_design
    window.combo_dim.setCurrentIndex(0)  # switch Case page to 2D
    design = Design(True, topo="Gyroid", l=6.8, t=0.45, arrangement="cross", s=0.10, height=0.10, Lx=0.20)
    case_ok = DesignCase(
        case=1, hot_fluid="air", T_in_h=430.0, P_in_h=200000.0, mdot_h=0.08,
        cold_fluid="water", T_in_c=300.0, P_in_c=150000.0, mdot_c=0.12,
        Q=None, dT=25.0, dPlim_h=0.05, dPlim_c=0.02,
    )
    before_rows = [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows]
    qd.last_result = {"cases": {1: case_ok}, "case_list": [case_ok], "params": {"rho_s": 7900.0, "arrangement": "cross"}, "all": [design], "feasible": [design]}
    qd._feasible_rows = [design]
    qd._selected_row = 0
    qd.transfer_to_parametric_bo()

    assert not page.is_parametric_mode()
    assert [r.to_raw_dict(include_signature=True) for r in cfg_w._cond_rows] == before_rows
    status = qd._qd_status.text()
    assert "当前算例不满足参数优化要求" in status
    assert "当前端口模板" not in status
