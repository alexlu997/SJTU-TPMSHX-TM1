from __future__ import annotations

from copy import deepcopy
import html
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QByteArray, Qt, Slot
from PySide6.QtGui import QFont, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSpinBox, QVBoxLayout

from tm1.applications.optimization import optimization_job as study
from tm1.data_types.compute_config import ComputeConfig
from tm1.run_control.logutil import get_logger

from tm1.applications.gui.ui.widgets.design_peek import ConditionCell, FrontListItem, ObjectiveCell, SelectedDesignData, SpecRow
from tm1.applications.gui.ui.theme.fmt import claim_reasons
from tm1.applications.gui.ui.widgets.inspector_drawer import BandHeader
from tm1.applications.gui.ui.panels.optimize_widgets import (
    _PHASE_LABELS, _box, _clear_layout, _lbl, _research_policy_label,
    _soft_break_tokens, _termination_label,
)
from tm1.applications.gui.ui.plotting.pareto_view import ParetoPoint
from tm1.applications.gui.ui.panels.parametric_opt_state import (
    FailedCandidateItem, ParametricSelectedDetails, PointBadge,
    all_failed_card_details, build_parametric_points, build_parametric_selected_data,
    failed_candidates, format_fine_check_tolerance_text, is_parametric_report,
    parametric_front_xy, parametric_live_summary, parametric_plot_title_note,
    preset_from_loaded_parametric_design, recommendation_track_badge,
)
from tm1.applications.gui.ui.widgets.readout_strip import ReadoutNotice
from tm1.applications.gui.ui.theme.symbols import SYM, rng, signed, val_unit
from tm1.applications.gui.ui.theme.theme import get_theme, resolve_cmap
from tm1.applications.gui.ui.shell.window_config import config_from_window

_log = get_logger(__name__)


class _OptimizeResultsMixin:
    def export_pareto_data(self):
        from PySide6.QtWidgets import QFileDialog, QMessageBox
        from tm1.applications.optimization.pareto_io import export_pareto_data as export
        if (report := self.report) is None: self.status.setText("没有可导出的优化结果。"); return
        export_report, export_kwargs = report, {}
        if is_parametric_report(report):
            if not self.is_idle(): self._report_notice("无法导出", "优化或细网复核任务运行中，请等待完成后再导出。", kind="warn"); return
            if self.last_output_dir is None: self._report_notice("Pareto 导出失败", "缺少原始优化归档目录，无法审计导出。", kind="err"); return
            study_dir = Path(self.last_output_dir)
            try: raw_disk = json.loads((study_dir / "optimization.json").read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError) as exc: self._report_notice("Pareto 导出失败", f"读取磁盘 optimization.json 失败：{exc}", kind="err"); return
            if raw_disk.get("recommendation_revision") != report.get("recommendation_revision"):
                if self._reload_parametric_study(study_dir, None): self._report_notice("记录版本已更新", "磁盘记录版本已更新，已重载最新结果，请重新导出。", kind="warn")
                return
            export_report, export_kwargs["study_dir"] = raw_disk, study_dir
        path, selected_filter = QFileDialog.getSaveFileName(self, "导出 Pareto 数据", str(Path(self.last_output_dir or ".") / "pareto_data.xlsx"), "Excel (*.xlsx);;CSV (*.csv)")
        if not path: return
        target = Path(path)
        if target.suffix.lower() not in (".csv", ".xlsx"): target = target.with_suffix(".csv" if "CSV" in selected_filter else ".xlsx")
        try: counts = export(export_report, target, **export_kwargs)
        except (KeyError, TypeError, ValueError, OSError, ImportError) as error:
            _log.exception("Could not export Pareto data"); QMessageBox.warning(self, "Pareto 导出失败", str(error)); return
        self.status.setText(f'已导出 {counts["n_usable"]} 个有效点，{counts["n_pareto"]} 个前沿点：{target}')

    def export_geometry(self):
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QFormLayout
        from tm1.applications.optimization.export_ntop_csv import MAX_EXPORT_POINTS
        report, index = self.report, self.selected_index
        if self._form._close_pending: return
        if report is None or index is None: self.status.setText("请先在 Pareto 图中选择一个方案。"); return
        if self.last_output_dir is None: self._report_notice("建模坐标导出失败", "缺少原始优化归档目录", kind="err"); return
        dialog = QDialog(self); dialog.setWindowTitle("导出所选方案的建模坐标"); layout = QFormLayout(dialog)
        layout.addRow(QLabel("各轴采样包含边界，单点取中面。坐标、L 和 t 均为 mm。\nLfield.csv 和 tfield.csv 可直接导入 nTop 标量点图。"))
        counts = []
        for axis, default in zip("xyz"[: report["dimension"]], (100, 50, 25)):
            edit = QSpinBox(dialog); edit.setRange(1, 999); edit.setValue(default); counts.append(edit); layout.addRow(f"{axis.upper()} 采样点", edit)
        size = QLabel(); layout.addRow(size)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel); layout.addRow(buttons)
        def update_size():
            c = int(np.prod([e.value() for e in counts]))
            size.setText(f"{c:,} 个采样点 · 上限 {MAX_EXPORT_POINTS:,} · 工作数组估算 {c * 128 / 1e6:.1f} MB")
            buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(c <= MAX_EXPORT_POINTS)
        for edit in counts: edit.valueChanged.connect(update_size)
        update_size(); buttons.accepted.connect(dialog.accept); buttons.rejected.connect(dialog.reject)
        if dialog.exec() != QDialog.DialogCode.Accepted or self._form._close_pending: return
        if not (target := QFileDialog.getExistingDirectory(self, "选择建模文件导出目录")) or self._form._close_pending: return
        key = uuid4().hex; self._exports[key] = report["history"][index]["index"]
        args = dict(study_dir=str(self.last_output_dir), design_index=index, out_parent=target, counts=[e.value() for e in counts])
        self.activity_changed.emit()
        try: self._form.worker_link.submit_job(key, "optimization.export_ntop", args, self._form.run_control.cpu_threads)
        except (OSError, ValueError) as error:
            self._exports.pop(key)
            if not self._exports: self._sync_parametric_actions()
            self.activity_changed.emit(); self._report_notice("建模坐标导出失败", str(error), kind="err")

    def pareto_ready(self) -> bool: return self._plotted_count > 0
    def field_ready(self) -> bool: return sum(bool(ax.images) for ax in self.field_canvas.figure.axes) == 2
    def volume_ready(self) -> bool: return self._volume_ready and self.volume_panel is not None and self.volume_panel._volume_actor is not None

    def _clear_preview(self) -> None:
        self.field_canvas.figure.clear(); self.volume_data = None; self._volume_ready = False
        for i in (1, 2): self.result_tabs.setTabEnabled(i, False); self._result_pill.set_tab_enabled(i, False)
        if self.volume_panel is not None: self.volume_panel.hide()

    def _disconnect_pick(self) -> None:
        if self._pick_id is not None:
            try: self.pareto_view.point_picked.disconnect(self._on_pareto_point_picked)
            except (RuntimeError, TypeError): pass
            self._pick_id = None

    def _is_uniform_baseline(self, row: dict[str, Any], *, constrained: bool) -> bool:
        if row.get("is_baseline") is True: return True
        if constrained: return False
        obj = row.get("objectives") or {}; pr, hg = obj.get("pressure_ratio"), obj.get("heat_gain_percent")
        return row.get("index") == 0 and isinstance(pr, (int, float)) and isinstance(hg, (int, float)) and abs(float(pr) - 1.0) <= 1e-9 and abs(float(hg)) <= 1e-9

    def _build_selected_panel_data(self, report: dict[str, Any], history_pos: int, *, l_range: tuple[float, float] | None = None, t_range: tuple[float, float] | None = None) -> SelectedDesignData:
        history = report["history"]; row, obj = history[history_pos], history[history_pos].get("objectives") or {}
        constrained, pareto_set = "mass_requirements" in report, set(report.get("pareto_indices") or ())
        on_front, plane_suffix = history_pos in pareto_set, (f"（{SYM['z']} 中面）" if report.get("dimension") == 3 else "")
        if constrained:
            from tm1.applications.optimization.mass_design import constraint_keys
            keys = constraint_keys(report["mass_requirements"])
            vals = [obj[k] for k in keys if k in obj and isinstance(obj[k], (int, float))]
            res_pct, mass = (100.0 * max(vals) if vals else None), obj.get("core_mass_kg")
            objectives = (ObjectiveCell("芯体质量", val_unit(f"{mass:.3f}", "kg") if isinstance(mass, (int, float)) else "—", tone="fg"), ObjectiveCell("最大约束残差", val_unit(signed(res_pct, "+.2f"), "%") if res_pct is not None else "—", tone="ok" if (res_pct is not None and res_pct <= 0) else "warn"))
            front_title, front_sort, tag, mass_constraint_text = "可行方案", "质量 ↑", ("最轻可行" if on_front else ("可行" if row.get("feasible") else "未达标")), ("逐项达标" if row.get("feasible") else "未达标")
        else:
            keys, hg, pr = (), obj.get("heat_gain_percent"), obj.get("pressure_ratio")
            objectives = (ObjectiveCell("平均有效换热提升", val_unit(signed(hg, "+.3f"), "%") if isinstance(hg, (int, float)) else "—", tone="ok" if (isinstance(hg, (int, float)) and hg > 0) else "fg"), ObjectiveCell("平均相对压降", f"{pr:.4f}" if isinstance(pr, (int, float)) else "—", tone="fg"))
            front_title, front_sort, tag, mass_constraint_text = "前沿方案", "压降比 ↑", ("Pareto 前沿" if on_front else ""), "未设置"
        phase_raw = row.get("phase")
        spec_rows = (
            SpecRow("状态", "数值合格" if row.get("status") == "completed" else str(row.get("status", "—")), status_kind="ok" if row.get("status") == "completed" else "warn"),
            SpecRow("阶段", _PHASE_LABELS.get(str(phase_raw), str(phase_raw)) if phase_raw else "—"),
            SpecRow(f"胞元 {SYM['L']}{plane_suffix}", rng(f"{l_range[0]:.2f}", f"{l_range[1]:.2f}", "mm") if l_range is not None else "—"),
            SpecRow(f"壁厚 {SYM['t']}{plane_suffix}", rng(f"{t_range[0]:.3f}", f"{t_range[1]:.3f}", "mm") if t_range is not None else "—"),
            SpecRow("质量约束", mass_constraint_text),
        )
        front_items = []
        for idx in self._plot_indices:
            h_row, h_obj = history[idx], history[idx].get("objectives") or {}; h_id = h_row.get("index", idx)
            if constrained:
                m_val, r_pct = float(h_obj.get("core_mass_kg", 0.0)), 100.0 * max(float(h_obj[k]) for k in keys if k in h_obj)
                front_items.append(FrontListItem(h_id, m_val, f"{m_val:.3f}", val_unit(signed(r_pct, "+.2f"), "%"), "ok" if r_pct <= 0 else "sub"))
            else:
                pr_v, hg_v = float(h_obj.get("pressure_ratio", 0.0)), float(h_obj.get("heat_gain_percent", 0.0))
                front_items.append(FrontListItem(h_id, pr_v, f"{pr_v:.4f}", val_unit(signed(hg_v, "+.3f"), "%"), "ok" if hg_v > 0 else "sub"))
        recorded = {}
        for cond in row.get("batch", {}).get("conditions", ()):
            claims = cond["claims"]
            lines = [f"A {cond['mass_flow_A_kg_s']:.4f} · B {cond['mass_flow_B_kg_s']:.4f}", "设计资格：" + {"eligible": "合格", "rejected": "不合格", "unverified": "未核实"}[claims["design"]["status"]], *claim_reasons(claims)]
            if claims["study"]["exception"] == "nu_re_extrapolation": lines.append("研究按 Nu-Re 外推例外接纳；严格资格未通过")
            recorded[cond["condition_id"]] = "\n".join(lines)
        report_conds = report.get("conditions") or ()
        cond_cells = tuple(ConditionCell("当前工况" if c.get("condition_id") == "current" else str(c.get("condition_id", "—")), c.get("mass_flow_A_kg_s"), c.get("mass_flow_B_kg_s"), recorded.get(c["condition_id"], "")) for c in report_conds)
        can_load = on_front and row.get("status") == "completed"
        return SelectedDesignData(int(row["index"]), objectives, spec_rows, tuple(front_items), cond_cells, tag, front_title, front_sort, "mass_requirements" if constrained else "mean", not (len(report_conds) == 1 and report_conds[0].get("condition_id") == "current"), can_load, can_load)

    def _populate_failed_card(self, baseline: dict[str, Any]) -> list[str]:
        try:
            details = study.baseline_failure_details(baseline, self.last_output_dir); reasons = details["reasons"]
        except (ValueError, OSError, KeyError, TypeError) as exc:
            details = {"condition": "—", "stage": "均匀基准", "details": [baseline.get("reason") or "", f"工况归档读取失败：{exc}"]}
            reasons = [r for r in details["details"] if r]
        self._fail_cond_val.setText(details["condition"]); self._fail_stage_val.setText(details["stage"])
        display_items = [text.replace("Re", SYM["Re"]).replace("Nu", SYM["Nu"]) for text in details["details"] if text]
        self._fail_reason_val.setText("；".join(display_items) if display_items else "—")
        self._fail_open_dir_btn.setEnabled(self._form.dialogs.resolve_output_directory(scope="optimization") is not None)
        return reasons

    def _apply_parametric_badge(self, badge: PointBadge, tol_text: str) -> None:
        t = get_theme(); font = self.parametric_status_badge.font()
        font.setWeight(QFont.Weight.ExtraBold if badge.bold else QFont.Weight.DemiBold); self.parametric_status_badge.setFont(font)
        self.parametric_status_badge.setText(badge.label)
        self.parametric_status_badge.setStyleSheet(f"color: {t.get(badge.tone, t['fg'])}; font-size: 13px; font-weight: {badge.weight}; background: transparent;")
        self.parametric_tolerance_label.setText(f"细网终验容差：{tol_text}"); self._parametric_status_banner.show()

    def _populate_failed_candidates(self, items: list[FailedCandidateItem]) -> None:
        self._failed_items = list(items); _clear_layout(self._failed_list_layout)
        self.failed_detail_label.clear(); self.failed_detail_label.hide()
        if not items: self._failed_candidates_box.hide(); return
        t = get_theme(); self._failed_band_header.set_count(len(items))
        row_qss = f"QPushButton {{ text-align: left; background: {t['canvas']}; color: {t['fg']}; border: 1px solid {t['border']}; border-radius: 5px; padding: 4px 8px; font-size: 11.5px; }} QPushButton:hover {{ background: {t['hover']}; }}"
        for item in items:
            full_txt = f"#{item.index}  {item.failure_label} · {item.reason}"
            btn = QPushButton(); btn.setMinimumWidth(0); btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed); btn.setCursor(Qt.CursorShape.PointingHandCursor); btn.setStyleSheet(row_qss)
            btn.setText(btn.fontMetrics().elidedText(full_txt, Qt.TextElideMode.ElideRight, 260)); btn.setToolTip(full_txt)
            btn.clicked.connect(lambda _=False, it=item: self._show_failed_candidate_detail(it)); self._failed_list_layout.addWidget(btn)
        self._failed_list_wrap.setVisible(True); self._failed_band_header.set_expanded(True); self._failed_candidates_box.show()

    def _set_fail_card_icon(self, tone: str) -> None:
        t = get_theme(); self._fail_card_icon_tone = tone
        inner = '<circle cx="12" cy="12" r="10"/><line x1="10" y1="9" x2="10" y2="15"/><line x1="14" y1="9" x2="14" y2="15"/>' if tone == "warn" else '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>'
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{t.get(tone, t["err"])}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">{inner}</svg>'
        pm = QPixmap(90, 90); pm.fill(Qt.GlobalColor.transparent); painter = QPainter(pm); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        QSvgRenderer(QByteArray(svg.encode())).render(painter); painter.end(); pm.setDevicePixelRatio(3); self._fail_card_icon.setPixmap(pm)

    def _clear_parametric_details(self) -> None:
        _clear_layout(self._parametric_details_layout); self._parametric_details_host.hide()

    def _populate_parametric_details(self, details: ParametricSelectedDetails) -> None:
        self._clear_parametric_details(); t = get_theme(); host_lay = self._parametric_details_layout

        def _wrap_lbl(text: str, color: str, *, size: float = 12, weight: int = 400) -> QLabel:
            disp = _soft_break_tokens(text); lb = _lbl(disp, color, size, weight, wrap=True, plain=True)
            lb.setMinimumWidth(0); lb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
            if disp != text or len(text) > 18: lb.setToolTip(text)
            return lb

        def _add_kv_band(title: str, rows: tuple[tuple[str, str], ...], *, count: int | None = None) -> None:
            if not rows: return
            host_lay.addWidget(BandHeader(title, count=count, collapsible=False, tokens=t))
            bw, bl = _box(margins=(16, 6, 16, 8), spacing=4)
            for name, val in rows:
                rw, rl = _box(QHBoxLayout, spacing=8); rl.addWidget(_lbl(name, t["sub"], 12, w=74), 0, Qt.AlignmentFlag.AlignTop); rl.addWidget(_wrap_lbl(val, t["fg"]), 1); bl.addWidget(rw)
            host_lay.addWidget(bw)

        _add_kv_band("控制工况", details.governing_lines); _add_kv_band("设计参数", details.param_lines, count=len(details.param_lines))
        if details.flip_reasons:
            host_lay.addWidget(BandHeader("细网翻转原因", collapsible=False, tokens=t))
            fw, fl = _box(margins=(16, 6, 16, 8)); fl.addWidget(_wrap_lbl("；".join(details.flip_reasons), t["err"], size=11.5)); host_lay.addWidget(fw)
        if details.condition_cells:
            ch = BandHeader("工况", count=len(details.condition_cells), collapsible=False, tokens=t); ch.set_right_widget(_lbl(f"目标：{details.condition_summary}", t["sub"], 11)); host_lay.addWidget(ch)
            cw, cl = _box(margins=(16, 6, 16, 8), spacing=6)
            cl.addWidget(_wrap_lbl("质量流量 m_A / m_B [kg/s]" + (f" · {details.condition_share}" if details.condition_share else ""), t["sub"], size=11, weight=500))
            for cell in details.condition_cells:
                card = QFrame(); card.setStyleSheet(f"QFrame {{ background: {t['canvas']}; border: 1px solid {t['border']}; border-radius: 6px; }}")
                cv = QVBoxLayout(card); cv.setContentsMargins(10, 6, 10, 6); cv.setSpacing(2); cv.addWidget(_wrap_lbl(cell.condition_id, t["fg"], size=12, weight=600))
                if cell.detail_text: cv.addWidget(_wrap_lbl(cell.detail_text, t["sub"], size=11.5))
                cl.addWidget(card)
            host_lay.addWidget(cw)
        if details.accuracy_text and details.accuracy_text != "—":
            host_lay.addWidget(BandHeader("精度说明", collapsible=False, tokens=t))
            aw, al = _box(margins=(16, 6, 16, 10)); al.addWidget(_wrap_lbl(details.accuracy_text, t["sub"], size=11.5)); host_lay.addWidget(aw)
        self._parametric_details_host.show()

    def _toggle_failed_list(self) -> None:
        visible = not self._failed_list_wrap.isVisible(); self._failed_list_wrap.setVisible(visible)
        self.failed_detail_label.setVisible(visible and bool(self.failed_detail_label.text())); self._failed_band_header.set_expanded(visible)

    def _show_failed_candidate_detail(self, item: FailedCandidateItem) -> None:
        self.failed_detail_label.setText(_soft_break_tokens(item.detail_text)); self.failed_detail_label.setToolTip(item.detail_text); self.failed_detail_label.show()

    def _render_pareto_view(self, points: list[ParetoPoint], front_indices: list[int], *, running: bool, log_msg: str, **set_kwargs) -> str | None:
        self._result_body_stack.setCurrentWidget(self.result_tabs)
        try:
            self.pareto_view.apply_theme(get_theme())
            self.pareto_view.set_data(points, selected_index=None, interactive=bool(points) and not running, draw_now=True, **set_kwargs)
            self.pareto_canvas.show(); self._plot_indices, self._plotted_count = front_indices, len(points)
            if points and not running: self.pareto_view.point_picked.connect(self._on_pareto_point_picked); self._pick_id = True
            return None
        except Exception as exc:
            _log.exception(log_msg)
            self._plot_indices, self._plotted_count = [], 0; self._disconnect_pick(); self.pareto_canvas.figure.clear(); self.pareto_canvas.hide()
            return f"{type(exc).__name__}: {exc}"

    def _show_parametric_pareto(self, report: dict[str, Any], *, running: bool = False):
        self._id_to_pos = {int(row["index"]): pos for pos, row in enumerate(report["history"])}
        points, front_positions, axis = build_parametric_points(report); failed_list = failed_candidates(report)
        st = str(report.get("status") or ""); no_usable = int(report.get("n_usable") or len(points)) == 0 and not running
        stopped_no_usable, all_failed = no_usable and st in ("paused", "cancelled"), no_usable and st not in ("paused", "cancelled")
        self._clear_parametric_details(); render_error = None
        if no_usable:
            self._plot_indices, self._plotted_count = [], 0; self.pareto_view.clear()
            details, t = all_failed_card_details(report), get_theme()
            for lb, cap in zip(self._fail_row_labels, ("可用率", "停止原因", "失败分类")): lb.setText(cap)
            self._set_fail_card_icon("warn" if stopped_no_usable else "err"); self._fail_card_title.setText(details["title"])
            self._fail_cond_val.setText(details["usable"]); self._fail_stage_val.setText(details["stop_reason"])
            self._fail_reason_val.setStyleSheet(f"color: {t['sub'] if stopped_no_usable else t['err']}; font-size: 12.5px; font-weight: 500; background: transparent;")
            self._fail_reason_val.setText(html.escape(details["failure_breakdown"]))
            self._fail_open_dir_btn.setEnabled(self._form.dialogs.resolve_output_directory(scope="optimization") is not None)
            self._result_body_stack.setCurrentWidget(self._failed_card_host)
        else:
            render_error = self._render_pareto_view(
                points, front_positions, running=running, log_msg="Could not render parametric optimization plot",
                mode=axis.plot_mode, title_note=parametric_plot_title_note(report), x_label=axis.x_label, y_label=axis.y_label,
                x_boundary=axis.x_boundary, y_boundary=axis.y_boundary, x_boundary_label=axis.x_boundary_label, y_boundary_label=axis.y_boundary_label,
                front_is_coarse=axis.front_is_coarse, front_xy=parametric_front_xy(report, axis),
            )
        self._parametric_action_bar.hide(); self.export_pareto_button.setEnabled(bool(points) and not running and self.last_output_dir is not None and self.is_idle())
        self._populate_failed_candidates(failed_list); track_badge = recommendation_track_badge(report)
        self._apply_parametric_badge(track_badge, format_fine_check_tolerance_text(report)); self.figures_changed.emit()
        if running: return render_error
        live_p, label = parametric_live_summary(report), _termination_label(report)
        self.kpi_q_caption.setText(live_p["best_caption"]); self.kpi_dp_caption.setText(live_p["usable_caption"])
        self._set_kpi(gen=label, best_q=live_p["best_value"], best_dp=live_p["usable_value"], eta="—")
        self.set_stage("running", "idle" if report["status"] == "failed" else "done"); self.set_stage("result", "active")
        if stopped_no_usable: summary, self._status_kind, self._status_short = f"{label} · 暂无可用设计 · {parametric_plot_title_note(report)}", "warn", label
        elif all_failed:
            summary, self._status_kind, self._status_short = f"未获得可用设计 · {parametric_plot_title_note(report)}", "err", "失败 · 无可用设计"
            if self._shell_attached: self._form.appearance.select_drawer_tab("opt", 0, open_drawer=True)
        else:
            summary = f"{label} · {track_badge.label} · {parametric_plot_title_note(report)}"
            self._status_kind = ("warn" if track_badge.status == "exploration" else "ok") if st == "completed" else ("warn" if st in ("cancelled", "paused") else "err")
            self._status_short = "完成" if st == "completed" else label
        if report.get("reason"): summary += f' · {report["reason"]}'
        if render_error: summary += f" · Pareto 绘图失败：{render_error}"
        self.summary_banner.setText(summary); self.status.setText(summary); self.fit_requested.emit(); self._notify_shell()
        return render_error

    def show_pareto(self, report, *, running: bool = False):
        self.report, self._action_notice, self.selected_index = report, None, None
        self.load_button.setEnabled(False); self.export_geometry_button.setEnabled(False); self.selected_panel.set_data(None)
        self._clear_preview(); self._disconnect_pick(); self.result_tabs.setCurrentWidget(self.pareto_canvas); self._result_pill.set_current_index(0, emit=False)
        if is_parametric_report(report): return self._show_parametric_pareto(report, running=running)
        self._parametric_status_banner.hide(); self._clear_parametric_details(); self._failed_candidates_box.hide()
        for lb, cap in zip(self._fail_row_labels, ("工况", "失败阶段", "原因")): lb.setText(cap)
        self._set_fail_card_icon("err"); self._fail_card_title.setText("搜索没有开始")
        self._fail_reason_val.setStyleSheet(f"color: {get_theme()['err']}; font-size: 12.5px; font-weight: 500; background: transparent;")
        history = report["history"]; self._id_to_pos = {int(row["index"]): pos for pos, row in enumerate(history)}
        usable, constrained = [r for r in history if r["status"] == "completed"], "mass_requirements" in report
        if constrained:
            from tm1.applications.optimization.mass_design import constraint_keys
            keys = constraint_keys(report["mass_requirements"])
            x_value = lambda row: 100.0 * max(row["objectives"][k] for k in keys)
            y_key, plot_mode = "core_mass_kg", "mass"
        else:
            x_value = lambda row: row["objectives"]["pressure_ratio"]
            y_key, plot_mode = "heat_gain_percent", "heat_pressure"
        pareto_set = set(report["pareto_indices"]); indices = sorted(report["pareto_indices"], key=lambda i: x_value(history[i])); rows = [history[i] for i in indices]
        baseline = report.get("baseline"); baseline_failed = isinstance(baseline, dict) and baseline.get("status") == "failed"
        points = [ParetoPoint(int(r["index"]), float(x_value(r)), float(r["objectives"][y_key]), str(r.get("phase") or ""), pos in pareto_set, self._is_uniform_baseline(r, constrained=constrained), bool(r.get("feasible", True))) for pos, r in enumerate(history) if r.get("status") == "completed"]
        render_error = None
        if baseline_failed and not running:
            self._plot_indices, self._plotted_count = [], 0; self.pareto_view.clear(); self._result_body_stack.setCurrentWidget(self._failed_card_host)
        else:
            render_error = self._render_pareto_view(points, indices, running=running, log_msg="Could not render optimization Pareto figure", mode=plot_mode, title_note=_research_policy_label(report))
        self.export_pareto_button.setEnabled(bool(usable) and not running); self.figures_changed.emit()
        if running: return render_error
        label = _termination_label(report); self._set_kpi(gen=label, **self._objective_kpis(report, rows), eta="—")
        self.set_stage("running", "idle" if report["status"] == "failed" else "done"); self.set_stage("result", "active")
        if baseline_failed:
            reasons = self._populate_failed_card(baseline); summary = "均匀基准失败" + "".join(f" · {r}" for r in reasons if r)
            self._status_kind, self._status_short = "err", "失败 · 均匀基准未通过"
            if self._shell_attached: self._form.appearance.select_drawer_tab("opt", 0, open_drawer=True)
        else:
            selection = f'{report["n_feasible"]} 个满足全部约束，{len(rows)} 个最轻方案' if constrained else f"{len(rows)} 个 Pareto 方案"
            summary = f'{label} · {selection} · {report["n_usable"]}/{report["n_evaluated"]} 个候选数值合格'
            self._status_kind, self._status_short = ("ok", "完成") if report["status"] == "completed" else (("warn" if report["status"] in ("cancelled", "paused") else "err"), label)
        if report.get("reason"): summary += f' · {report["reason"]}'
        if render_error:
            summary += f" · Pareto 绘图失败：{render_error}"; self._action_notice = ReadoutNotice("绘图失败", render_error, kind="err")
            if self._shell_attached: self._form.dialogs.notify(f"Pareto 绘图失败：{render_error}", kind="error")
        self.summary_banner.setText(summary); self.status.setText(summary); self._rebuild_condition_table(); self.fit_requested.emit(); self._notify_shell()
        return render_error

    def _history_pos_for_id(self, design_id: int) -> int | None: return self._id_to_pos.get(design_id) if isinstance(self.report, dict) else None
    def _on_pareto_point_picked(self, design_id: int) -> None: self.select_design(design_id)

    def select_design(self, design_id: int) -> None:
        if not isinstance(self.report, dict) or (pos := self._history_pos_for_id(design_id)) is None: return
        row = self.report["history"][pos]
        if row.get("status") != "completed": return
        self.selected_index = pos; self.pareto_view.set_selected_index(int(row["index"]))
        if is_parametric_report(self.report):
            self.load_button.setEnabled(False); self.export_geometry_button.setEnabled(False)
            data, badge, tol_text, details = build_parametric_selected_data(self.report, pos, self._plot_indices)
            self._apply_parametric_badge(badge, tol_text); self._populate_parametric_actions(self.report, row)
            self.selected_panel.set_data(data); self._populate_parametric_details(details)
        else:
            on_front = pos in set(self.report.get("pareto_indices") or ())
            self.load_button.setEnabled(on_front); self.export_geometry_button.setEnabled(on_front)
            l_range, t_range = self._preview_selected_design(row.get("x_decision"))
            self.selected_panel.set_data(self._build_selected_panel_data(self.report, pos, l_range=l_range, t_range=t_range))
        if self._shell_attached: self._form.appearance.select_drawer_tab("opt", 1, open_drawer=True)
        self._notify_shell()

    def _preview_selected_design(self, x_decision) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
        return (None, None) if x_decision is None else self.show_field_preview(x_decision, switch_to_field=False)

    def load_selected(self):
        if is_parametric_report(self.report): self._load_parametric_selected(); return
        form = self._form
        try:
            current, index = config_from_window(form, strict=True), self.selected_index
            row, design_id = self.report["conditions"][0], self.report["history"][index]["index"]
            if self.last_output_dir is None: raise ValueError("缺少原始优化归档目录")
            args = dict(study_dir=str(self.last_output_dir), design_index=index, current_config=current.to_dict())
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc: self._report_notice("连续场载入失败", str(exc), kind="err"); return
        form._form_query("optimization.load_design", args, lambda res: self._apply_design(res, row, design_id), on_error=lambda err: self._report_notice("连续场载入失败", err["message"], kind="err"))

    def _load_parametric_selected(self) -> None:
        form = self._form
        if form._close_pending or not self.is_idle(): return
        try:
            if (row := self._selected_parametric_row()) is None: raise ValueError("请先选择一个已完成的参数优化方案")
            if self.last_output_dir is None: raise ValueError("缺少原始优化归档目录")
            cond_id, grid = self.parametric_cond_combo.currentData(), self.parametric_grid_combo.currentData()
            if not isinstance(cond_id, str) or not cond_id: raise ValueError("请选择要载入的工况")
            if grid not in ("coarse", "fine"): raise ValueError("请选择有效的网格（粗网或细网）")
            design_id = int(row["index"])
            args = {"study_dir": str(self.last_output_dir), "design_index": design_id, "current_config": config_from_window(form, strict=True).to_dict(), "condition_id": cond_id, "grid": grid}
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc: self._report_notice("三维算例载入失败", str(exc), kind="err"); return
        form._form_query("optimization.load_design", args, lambda res: self._apply_parametric_design(res, design_id), on_error=lambda err: self._report_notice("三维算例载入失败", err["message"], kind="err"))

    def _apply_parametric_design(self, result: dict[str, Any], design_id: int) -> None:
        form = self._form
        if form._close_pending or not self.is_idle(): return
        try:
            if not isinstance(raw_cfg := (result.get("config") if isinstance(result, dict) else None), dict): raise ValueError("载入结果缺少有效的三维算例配置")
            preset = preset_from_loaded_parametric_design(form, ComputeConfig.from_dict(raw_cfg, prepared_grid=True).validate())
            cond_id, grid_zh = str(result.get("condition_id") or ""), ("细网" if result.get("grid") == "fine" else "粗网")
            form.case_files.apply_user_preset(preset, partial=True, show_notice=False, source_name=f"参数优化方案 #{design_id} · {cond_id} ({grid_zh})")
        except (OSError, ValueError, TypeError, KeyError) as exc: self._report_notice("三维算例载入失败", str(exc), kind="err"); return
        self._action_notice = None; self.refresh_setup(); form.workbench.switch_tab("layout")
        lr = result.get("low_re_heat_share") or {}
        lr_a = f"{100.0 * lr['A']:.2f}%" if isinstance(lr.get("A"), (int, float)) else "—"
        lr_b = f"{100.0 * lr['B']:.2f}%" if isinstance(lr.get("B"), (int, float)) else "—"
        detail = f"方案 #{design_id} · 工况 {cond_id} · {grid_zh}（{'已圆整' if result.get('rounding_applied') else '原值'}）· 低 Re A {lr_a} / B {lr_b}"
        self.status.setText(f"已载入三维算例：{detail}")
        if self._shell_attached: form.dialogs.notify(f"已载入三维算例：{detail}", kind="success", duration_ms=3500)

    def _apply_design(self, result, row, design_id):
        form, config = self._form, result["config"]; is_3d = config["solver"]["Nz"] >= 2
        self._action_notice = None; form._continuous_field_spec = config["zones"]["config"]; form._pareto_x_decision = None; form.chk_zones.setChecked(True)
        for side in "AB":
            fluid = config[f"fluid_{side}"]
            if is_3d: getattr(form, f"le_mass_flow{side}").setText(format(row[f"mass_flow_{side}_kg_s"], ".17g")); getattr(form, f"combo_inlet_mode{side}").setCurrentIndex(1)
            form._set_temp_K(getattr(form, f"le_Tin{side}"), fluid["T_in_K"])
            getattr(form, f"le_Pin{side}").setText(format(fluid["P_in_Pa"], ".17g")); getattr(form, f"le_u{side}").setText(format(fluid["u_mps"], ".17g"))
        form.case_files.invalidate_results_for_preset_load(); form.case_files.resync_undo_baseline(); self.refresh_setup()
        self.status.setText(f'已载入完整 {"XYZ" if is_3d else "XY"} 连续场 · 工况 {row["condition_id"]} · 总质量流量保持不变')
        form.dialogs.notify(f"已载入方案 #{design_id} 到算例计算", kind="success", duration_ms=3500)

    @Slot()
    def show_field_preview(self, x_decision=None, *, switch_to_field: bool = True):
        from matplotlib.ticker import MaxNLocator
        from tm1.physical_models.continuous_field import decision_bounds, from_decision_vector
        try:
            if x_decision is None and (cur_spec := self._form._continuous_field_spec) is not None and self._form.chk_zones.isChecked():
                cfg, spec = config_from_window(self._form, strict=True).validate(), deepcopy(cur_spec); x_decision = spec.pop("x_decision")
            elif x_decision is None:
                cfg, spec = self.capture_case().validate(), self.field_spec()
                low, high = decision_bounds(spec["n_ctrl_x"], spec["n_ctrl_y"], spec["symmetric_y"], spec["L_bounds"], spec["t_bounds"], n_ctrl_z=spec.get("n_ctrl_z")); x_decision = (low + high) / 2
            else:
                cfg, spec = ComputeConfig.from_dict(self.report["conditions"][0]["config"]), self.report["field_spec"]
            geom = cfg.geometry
            field = from_decision_vector(x_decision, geom.tpms, geom.k_s_W_mK, geom.L_dom_m, geom.H_dom_m, **spec, **({"Lz_domain": geom.Lz_m} if "n_ctrl_z" in spec else {}))
            if "n_ctrl_z" in spec:
                L_vol, t_vol = field.evaluate_volume(80, 40, 41)
                volume = dict(L_mm=L_vol, t_mm=t_vol, dx=np.full(80, geom.L_dom_m / 80), dy=np.full(40, geom.H_dom_m / 40), dz=np.full(41, geom.Lz_m / 41), flow_dir=None)
                L, t_arr, suffix = L_vol[:, :, 20], t_vol[:, :, 20], f" · z = {geom.Lz_m * 500:g} mm"
            else:
                volume = None; L, t_arr = field.evaluate_grid(80, 40); suffix = ""
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            self._clear_preview(); self.figures_changed.emit(); self._report_notice("连续场预览失败", str(exc), kind="err"); return None, None
        l_range, t_range = (float(np.min(L)), float(np.max(L))), (float(np.min(t_arr)), float(np.max(t_arr)))
        canvas = self.field_canvas; fig = canvas.figure; fig.clear(); theme = get_theme(); fig.set_facecolor(theme["fig_bg"])
        axes = fig.subplots(2, 1, sharex=True)
        for ax, (name, values) in zip(axes, (("L", L), ("t", t_arr))):
            ax.set_facecolor(theme["ax_bg"])
            im = ax.imshow(values.T, origin="lower", aspect="equal", cmap=resolve_cmap(f"{name}_mm"), vmin=spec[f"{name}_bounds"][0], vmax=spec[f"{name}_bounds"][1], extent=[0, geom.L_dom_m * 1e3, 0, geom.H_dom_m * 1e3])
            ax.set_title(f"{name}(x,y){suffix}", color=theme["ax_text"], fontsize=11, loc="left"); ax.set_ylabel("y [mm]", color=theme["ax_text"]); ax.tick_params(colors=theme["ax_text"], labelsize=9, length=3)
            for spine in ax.spines.values(): spine.set_edgecolor(theme["ax_spine"])
            cb = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.025, pad=0.025, aspect=25, ticks=MaxNLocator(nbins=4, steps=[1, 2, 5, 10]), format="%g")
            cb.set_label(f"{name} [mm]", color=theme["ax_text"], fontsize=9); cb.ax.tick_params(colors=theme["ax_text"], labelsize=8, length=2); cb.outline.set_visible(False)
        axes[-1].set_xlabel("x [mm]", color=theme["ax_text"]); canvas.axes = [[ax] for ax in axes]
        self.volume_data, self._volume_ready = volume, False
        self.result_tabs.setTabEnabled(2, volume is not None); self.result_tabs.setTabEnabled(1, True)
        self._result_pill.set_tab_enabled(2, volume is not None); self._result_pill.set_tab_enabled(1, True)
        if switch_to_field:
            self._result_body_stack.setCurrentWidget(self.result_tabs); self.result_tabs.setCurrentWidget(canvas); self._result_pill.set_current_index(1, emit=False)
            self.set_stage("result", "active"); self._form.workbench.switch_tab("pareto")
        canvas.draw_idle(); self.figures_changed.emit()
        return l_range, t_range

    @Slot()
    def show_field_volume(self):
        if self._form._close_pending or self.result_tabs.currentWidget() is not self.volume_host or self.volume_data is None or self.volume_ready() or self._volume_loading: return
        if self.volume_panel is not None: self.volume_panel.hide()
        self.volume_placeholder.show(); self._volume_ready = False; self._volume_loading = True
        self._form.workbench.prepare_3d(self._show_prepared_field_volume) if self.volume_panel is None else self._show_prepared_field_volume()

    def _show_prepared_field_volume(self):
        try:
            if self._form._close_pending or self.result_tabs.currentWidget() is not self.volume_host or self.volume_data is None: return
            if (panel := self.volume_panel) is None:
                if self._form.workbench.import_error: raise RuntimeError(self._form.workbench.import_error)
                from tm1.applications.gui.ui.vis3d.panel import ThreeDVisPanel
                panel = ThreeDVisPanel(self.volume_host); panel.restore_color_ranges(self._volume_ranges); panel.hide()
                self.volume_host.layout().addWidget(panel, 1); self.volume_panel = panel
            panel.set_fields(**self.volume_data)
            if panel._volume_actor is None: raise RuntimeError("未能生成三维体图，请检查显示设备或重新打开预览")
            self._volume_ready = True; self.volume_placeholder.hide(); panel.show()
        except Exception as exc:
            _log.exception("Could not render optimization volume"); self.volume_placeholder.setText(f"三维连续场显示失败：{exc}")
        finally:
            self._volume_loading = False; self.figures_changed.emit()

    def restore_volume_ranges(self, ranges):
        self._volume_ranges = deepcopy(ranges)
        if self.volume_panel is not None: self.volume_panel.restore_color_ranges(ranges)

