from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import html
import json
from math import isfinite
from pathlib import Path
import re
import time
from typing import Any
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QByteArray, QPointF, QRectF, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractSpinBox, QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QMenu, QProgressBar, QPushButton, QSizePolicy, QSpinBox, QStackedWidget,
    QTabWidget, QVBoxLayout, QWidget,
)

from tm1.applications.gui.controllers.user_storage import optimization_output_dir
from tm1.applications.optimization import optimization_job as study
from tm1.applications.records import read_record
from tm1.data_types.compute_config import ComputeConfig, ZoneInputConfig
from tm1.model_configs.df_domain import TRAIN_L, TRAIN_T
from tm1.run_control.logutil import get_logger

from .builders_base import collapsible_section
from .design_peek import ConditionCell, FrontListItem, ObjectiveCell, SelectedDesignData, SelectedDesignPanel, SpecRow, format_objective_summary
from .field_factory import UnitLineEdit
from .fmt import claim_reasons
from .icons import icon
from .inspector_drawer import BandHeader
from .matplotlib_canvas import MatplotlibCanvas
from .pareto_view import ParetoPoint, ParetoView
from .parametric_opt_config import ParametricConfigWidget
from .parametric_opt_state import (
    FailedCandidateItem, ParametricSelectedDetails, PointBadge, QuickToBoSeed,
    all_failed_card_details, build_parametric_points, build_parametric_selected_data,
    can_run_single_fine_check, failed_candidates, format_fine_check_tolerance_text,
    has_completed_fine_grid, is_parametric_report, parametric_front_xy,
    parametric_live_summary, parametric_plot_title_note, parametric_readout_spec,
    preset_from_loaded_parametric_design, read_fine_check_tolerances, recommendation_track_badge,
)
from .quick_design_panel import _SegmentedChoice
from .readout_strip import ReadoutItem, ReadoutNotice
from .symbols import SYM, TIMES, rng, signed, val_unit
from .theme import RADIUS_BTN, RADIUS_INPUT, get_theme, resolve_cmap
from .window_config import config_from_window

_log = get_logger(__name__)
_FIELD_WIDTH_DESKTOP, _FIELD_WIDTH_COMPACT = 196, 176
_FLUID_LABELS = {"air": "空气", "water": "水", "sco₂": "sCO₂", "co₂": "CO₂"}
_PHASE_LABELS = {"initial": "初始候选", "iteration": "迭代候选"}
_ALIGN_LV = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
_ALIGN_RV = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter

def _enable_tnum(widget: QWidget) -> None:
    font = widget.font(); font.setFeature(QFont.Tag("tnum"), 1); widget.setFont(font)

def _clear_layout(lay) -> None:
    while lay.count():
        if (w := lay.takeAt(0).widget()) is not None:
            w.hide(); w.setParent(None); w.deleteLater()

def _box(layout_cls=QVBoxLayout, margins=(0, 0, 0, 0), spacing: int = 0, *, bg: str | None = None, parent: QWidget | None = None):
    w = QWidget(parent)
    w.setStyleSheet(f"background: {bg};" if bg else "background: transparent;")
    lay = layout_cls(w)
    lay.setContentsMargins(*margins); lay.setSpacing(spacing)
    return w, lay

def _lbl(text: str, color: str, size: float = 12.5, weight: int = 400, *, wrap: bool = False, rich: bool = False, plain: bool = False, align=None, h: int | None = None, w: int | None = None, pad: str = "", tnum: bool = False) -> QLabel:
    lb = QLabel(text)
    if wrap: lb.setWordWrap(True)
    if rich: lb.setTextFormat(Qt.TextFormat.RichText)
    elif plain: lb.setTextFormat(Qt.TextFormat.PlainText)
    if align is not None: lb.setAlignment(align)
    if h is not None: lb.setFixedHeight(h)
    if w is not None: lb.setFixedWidth(w)
    if tnum: _enable_tnum(lb)
    extra = f" {pad}" if pad else ""
    lb.setStyleSheet(f"color: {color}; font-size: {size:g}px; font-weight: {weight}; background: transparent; border: none;{extra}")
    return lb

def _sec_btn_qss(t: dict[str, Any], *, border_key: str = "border_strong", radius: int = RADIUS_BTN, pad: str = "0 11px", size: str = "12.5px") -> str:
    return (
        f"QPushButton {{ background: {t['panel']}; color: {t['fg']}; border: 1px solid {t[border_key]}; border-radius: {radius}px; padding: {pad}; font-size: {size}; font-weight: 500; }}"
        f"QPushButton:hover {{ background: {t['hover']}; border-color: {t['border_strong']}; }}"
        f"QPushButton:disabled {{ color: {t['tert']}; border-color: {t['border']}; }}"
    )

def _mk_btn(text: str, qss: str, *, h: int = 30, enabled: bool = True, tip: str = "", ico=None, slot=None, parent: QWidget | None = None) -> QPushButton:
    btn = QPushButton(text, parent); btn.setFixedHeight(h); btn.setEnabled(enabled)
    btn.setCursor(Qt.CursorShape.PointingHandCursor); btn.setStyleSheet(qss)
    if tip: btn.setToolTip(tip)
    if ico is not None: btn.setIcon(ico); btn.setIconSize(QSize(13, 13))
    if slot is not None: btn.clicked.connect(slot)
    return btn

def _spin_qss(t: dict[str, Any]) -> str:
    return (
        f"QAbstractSpinBox {{ background: {t['inp_bg']}; color: {t['inp_fg']}; font-family: {t['mono_family']}; border: 1px solid {t['inp_border']}; border-radius: {RADIUS_INPUT}px; padding: 2px 6px; font-size: 12px; }}"
        f"QAbstractSpinBox:focus {{ border: 1.5px solid {t['inp_focus']}; }}"
        "QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { subcontrol-origin: border; width: 0px; height: 0px; border: none; }"
    )

def _combo_qss(t: dict[str, Any], size: str = "12.5px", pad: str = "2px 8px") -> str:
    return f"QComboBox {{ background: {t['inp_bg']}; color: {t['inp_fg']}; border: 1px solid {t['inp_border']}; border-radius: {RADIUS_INPUT}px; padding: {pad}; font-size: {size}; }}"

class _Hairline(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(1); self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, event) -> None:
        p = QPainter(self); p.setPen(QPen(QColor(get_theme()["border"]), 0.5)); p.drawLine(QPointF(0.0, 0.25), QPointF(float(self.width()), 0.25)); p.end()

class _CrispPanel(QFrame):
    def __init__(self, radius: float = 11.0, bg_key: str = "panel", parent: QWidget | None = None):
        super().__init__(parent)
        self._radius, self._bg_key = radius, bg_key
        self.setStyleSheet("background: transparent; border: none;")

    def paintEvent(self, event) -> None:
        theme = get_theme(); p = QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(theme[self._bg_key])); p.setPen(QPen(QColor(theme["border"]), 0.5))
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0), self._radius, self._radius); p.end()

class _OptPillIsland(QFrame):
    current_changed = Signal(int)

    def __init__(self, labels: tuple[str, ...], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._current, self._buttons = 0, []
        self.setObjectName("optPillIsland"); self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        outer = QHBoxLayout(self); outer.setContentsMargins(3, 3, 3, 3); outer.setSpacing(0)
        self._track = QFrame(); self._track.setObjectName("optPillTrack")
        tl = QHBoxLayout(self._track); tl.setContentsMargins(2, 2, 2, 2); tl.setSpacing(2)
        for idx, text in enumerate(labels):
            btn = QPushButton(text); btn.setFixedHeight(26); btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, i=idx: self._pick(i)); self._buttons.append(btn); tl.addWidget(btn)
        outer.addWidget(self._track); self.apply_theme()

    def _pick(self, idx: int) -> None:
        if 0 <= idx < len(self._buttons) and self._buttons[idx].isEnabled(): self.set_current_index(idx, emit=True)

    def set_tab_enabled(self, idx: int, enabled: bool) -> None:
        if 0 <= idx < len(self._buttons):
            self._buttons[idx].setEnabled(bool(enabled))
            self._buttons[idx].setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor)

    def set_current_index(self, idx: int, *, emit: bool = False) -> None:
        clamped = max(0, min(int(idx), len(self._buttons) - 1))
        changed, self._current = clamped != self._current, clamped
        self.apply_theme()
        if emit and changed: self.current_changed.emit(clamped)

    def apply_theme(self) -> None:
        t = get_theme()
        self.setStyleSheet(f"QFrame#optPillIsland {{ background: {t['popover']}; border: 1px solid {t['border']}; border-radius: {RADIUS_BTN}px; }}")
        self._track.setStyleSheet(f"QFrame#optPillTrack {{ background: {t['sunken']}; border: none; border-radius: {RADIUS_INPUT}px; }}")
        on_qss = f"QPushButton {{ background: {t['seg_on']}; color: {t['fg']}; border: 1px solid {t['border']}; border-radius: 5px; padding: 0 11px; font-size: 12px; font-weight: 600; }}"
        off_qss = f"QPushButton {{ background: transparent; color: {t['sub']}; border: none; border-radius: 5px; padding: 0 11px; font-size: 12px; font-weight: 400; }} QPushButton:hover {{ color: {t['fg']}; }} QPushButton:disabled {{ color: {t['tert']}; }}"
        for idx, btn in enumerate(self._buttons): btn.setStyleSheet(on_qss if idx == self._current else off_qss)

class OptimizationPage(QWidget):
    activity_changed = Signal()
    figures_changed = Signal()
    fit_requested = Signal()

    def __init__(self, form):
        super().__init__(form)
        self._form = form
        self.conditions = self.mass_requirements = self.report = self.last_output_dir = self.selected_index = None
        self._plot_indices: list[int] = []; self._id_to_pos: dict[int, int] = {}; self._plotted_count = 0; self._pick_id = None
        self.volume_panel = self.volume_data = None; self._volume_ready = self._volume_loading = False; self._volume_ranges: dict[str, Any] = {}
        self._study_key = self._active_job_kind = self._active_study_dir = self._fine_check_design_id = self.active_directory = None
        self._failed_items: list[FailedCandidateItem] = []; self._exports: dict[str, Any] = {}
        self._pending_update = self._live_update = self._action_notice = None
        self._launching = self._awaiting_first_update = self._stop_requested = self._pause_requested = self._compact = self._shell_attached = False
        self._last_drawn, self._status_kind, self._status_short = -1, "idle", "空闲"
        self._rule_a_grids: list[QGridLayout] = []; self._rule_a_fields: list[QWidget] = []; self._pair_containers: list[tuple[QWidget, tuple[QWidget, ...]]] = []
        link = form.worker_link
        link.job_event.connect(self._job_event); link.job_snapshot.connect(self._job_snapshot)
        link.job_error.connect(self._job_error); link.action_error.connect(self._action_error)
        self._update_timer = QTimer(self, singleShot=True, interval=0); self._update_timer.timeout.connect(self._apply_update)
        self._live_timer = QTimer(self); self._live_timer.setInterval(1000); self._live_timer.timeout.connect(self._draw_live)
        self._build(form)
        self.stack.currentChanged.connect(self._fit_page)
        self.refresh_setup()

    def drawer_tabs(self) -> tuple[tuple[str, QWidget], ...]:
        return (("搜索配置", self._config_drawer_body), ("所选方案", self._selected_drawer_body))

    def header_widgets(self) -> tuple[QWidget, QWidget, QWidget, QWidget, QWidget]:
        return (self._opt_status_badge, self.resume_button, self.pause_button, self.cancel_button, self.start_button)

    def attach_to_shell(self) -> None:
        self._shell_attached = True
        toolbar = self._form._field_toolbar
        self._result_pill.setParent(toolbar); toolbar.layout().insertWidget(0, self._result_pill); self._result_pill.setVisible(False)
        self._apply_field_widths()
        if (btn_export := getattr(self._form, "btn_export", None)) is not None and btn_export.menu() is not None:
            menu = btn_export.menu()
            self._act_export_pareto = menu.addAction("导出 Pareto 数据 — CSV / XLSX", self.export_pareto_data)
            menu.aboutToShow.connect(self._sync_export_menu_action)
        self._notify_shell()

    def _report_notice(self, title: str, detail: str, *, kind: str = "err") -> None:
        full = f"{title}：{detail}" if detail else title
        self.status.setText(full); self._opt_status_badge.setToolTip(full); self._action_notice = ReadoutNotice(title, detail, kind=kind)
        if self._shell_attached:
            self._form.dialogs.notify(full, kind="error" if kind == "err" else ("warn" if kind == "warn" else "success"))
            self._notify_shell()

    def _sync_export_menu_action(self) -> None:
        if (act := getattr(self, "_act_export_pareto", None)) is None: return
        on_opt = self._form.workbench.active_tab == "pareto"
        act.setVisible(on_opt); act.setEnabled(on_opt and self.export_pareto_button.isEnabled())

    def status_badge_spec(self) -> tuple[str, str]: return self._status_kind, self._status_short

    def has_exportable_result(self) -> bool:
        return bool(self.pareto_ready() or self.field_ready() or self.volume_ready() or self.export_pareto_button.isEnabled())

    def readout_spec(self) -> tuple[list[ReadoutItem], ReadoutNotice | None]:
        if self._awaiting_first_update or self._launching: return [], None
        rep = self._live_update[0]["report"] if (self._study_key is not None and self._live_update is not None) else self.report
        if not isinstance(rep, dict): return [], self._action_notice
        if is_parametric_report(rep):
            return parametric_readout_spec(rep, self.selected_index, is_idle=self.is_idle(), eta_text=self.kpi_eta.text(), action_notice=self._action_notice)
        n_eval, budget, n_usable = rep.get("n_evaluated"), rep.get("design_budget"), rep.get("n_usable")
        eval_text = f"{n_eval} / {budget}" if isinstance(n_eval, int) and isinstance(budget, int) else (str(n_eval) if isinstance(n_eval, int) else "—")
        usable_text = str(n_usable) if isinstance(n_usable, int) else "—"
        baseline = rep.get("baseline")
        if isinstance(baseline, dict) and baseline.get("status") == "failed":
            elapsed = rep.get("elapsed_s") if isinstance(rep.get("elapsed_s"), (int, float)) else baseline.get("elapsed_s")
            ok_el = isinstance(elapsed, (int, float)) and isfinite(elapsed)
            return [ReadoutItem("已评估", eval_text), ReadoutItem("合格", usable_text), ReadoutItem("用时", f"{elapsed:.1f}" if ok_el else "—", "s" if ok_el else "")], None
        constrained = "mass_requirements" in rep
        items = [ReadoutItem("已评估", eval_text), ReadoutItem("合格", usable_text), ReadoutItem("可行", str(rep["n_feasible"]) if isinstance(rep.get("n_feasible"), int) else "—") if constrained else ReadoutItem("前沿", str(len(rep.get("pareto_indices") or ())))]
        history = rep.get("history") or []
        sel = history[self.selected_index] if self.selected_index is not None and 0 <= self.selected_index < len(history) else None
        if sel is not None and isinstance(sel.get("objectives"), dict):
            obj, idx = sel["objectives"], sel.get("index", self.selected_index)
            if constrained:
                from tm1.applications.optimization.mass_design import constraint_keys
                mass = obj.get("core_mass_kg"); ok_m = isinstance(mass, (int, float)) and isfinite(mass)
                items.append(ReadoutItem(f"方案 #{idx} 芯体质量", f"{mass:.3f}" if ok_m else "—", "kg" if ok_m else ""))
                if vals := [obj[k] for k in constraint_keys(rep["mass_requirements"]) if k in obj and isinstance(obj[k], (int, float))]:
                    res_pct = 100.0 * max(vals)
                    items.append(ReadoutItem("最大残差", signed(res_pct, "+.2f"), "%", tone="ok" if res_pct <= 0 else "warn"))
            else:
                hg, pr = obj.get("heat_gain_percent"), obj.get("pressure_ratio")
                items.append(ReadoutItem(f"方案 #{idx} 换热提升", signed(hg, "+.3f"), "%", tone="ok" if hg > 0 else "fg") if isinstance(hg, (int, float)) and isfinite(hg) else ReadoutItem(f"方案 #{idx} 换热提升", "—"))
                items.append(ReadoutItem("相对压降", f"{pr:.4f}" if isinstance(pr, (int, float)) and isfinite(pr) else "—"))
        elif not self.is_idle():
            items.append(ReadoutItem("剩余时间", self.kpi_eta.text()))
        notice = self._action_notice or {"cancelled": ReadoutNotice("已取消", "保留已完成样本", kind="warn"), "paused": ReadoutNotice("已暂停", "已保存检查点，可继续任务", kind="warn"), "failed": ReadoutNotice("运行中止", str(rep.get("reason") or "详见状态记录"), kind="err")}.get(rep.get("status"))
        return items, notice

    def _bound_spin_min_width(self) -> int:
        needed = 0
        for spin in self.bounds.values():
            edit = spin.lineEdit(); spin.ensurePolished(); edit.ensurePolished(); m = edit.textMargins()
            fm = edit.fontMetrics()
            needed = max(needed, max(fm.horizontalAdvance(spin.text()), fm.horizontalAdvance(spin.textFromValue(spin.maximum()) + spin.suffix())) + m.left() + m.right() + 20)
        return needed

    def _apply_field_widths(self) -> None:
        base, pair_gap = (_FIELD_WIDTH_COMPACT if self._compact else _FIELD_WIDTH_DESKTOP), 6
        width = max(base, max((base - pair_gap) // 2, self._bound_spin_min_width()) * 2 + pair_gap)
        for grid in self._rule_a_grids: grid.setColumnMinimumWidth(1, width)
        for widget in self._rule_a_fields: widget.setFixedWidth(width)
        for container, children in self._pair_containers:
            container.setFixedWidth(width); n = len(children); gap = 4 if n == 3 else pair_gap; each = (width - gap * (n - 1)) // n
            for child in children: child.setFixedWidth(each)

    def set_compact(self, compact: bool) -> None:
        if self._compact != (compact := bool(compact)):
            self._compact = compact; self._apply_field_widths(); self.pareto_view.set_compact(compact); self.selected_panel.set_compact(compact)

    def _notify_shell(self) -> None:
        if not self._shell_attached: return
        from .builders_sidebar import refresh_header_status, update_result_sidebar_visibility
        refresh_header_status(self._form); update_result_sidebar_visibility(self._form)
        if (refresh_nav := getattr(self._form, "_refresh_workbench_navigation", None)) is not None: refresh_nav()

    def _open_output_dir(self) -> None:
        self._form.dialogs.open_output_folder(self.last_output_dir) if self.last_output_dir is not None else self._form.dialogs.open_output_folder(scope="optimization")

    def _open_status_menu(self) -> None:
        menu, t = QMenu(self._opt_status_badge), get_theme()
        menu.setStyleSheet(f"QMenu {{ background: {t['popover']}; color: {t['fg']}; border: 1px solid {t['border_strong']}; border-radius: {RADIUS_INPUT}px; padding: 4px; }} QMenu::item {{ padding: 6px 14px; border-radius: 5px; }} QMenu::item:selected {{ background: {t['accent_soft']}; color: {t['accent_fg']}; }}")
        menu.addAction("打开输出目录", self._open_output_dir).setEnabled(self._form.dialogs.resolve_output_directory(scope="optimization") is not None)
        menu.addAction("导出 Pareto 数据…", self.export_pareto_data).setEnabled(self.export_pareto_button.isEnabled())
        menu.exec(self._opt_status_badge.mapToGlobal(self._opt_status_badge.rect().bottomLeft()))

    def _make_rule_a_section(self, title: str, rows: list[tuple[Any, QWidget]], *, first: bool = False, actions: tuple[tuple[str, Any], ...] = (), count: int | None = None) -> tuple[QWidget, BandHeader]:
        t = get_theme()
        wrap, vl = _box(); header = BandHeader(title, first=first, collapsible=False, count=count, actions=actions, tokens=t); vl.addWidget(header)
        body, grid = _box(QGridLayout, (16, 8, 16, 10))
        grid.setHorizontalSpacing(10); grid.setVerticalSpacing(7); grid.setColumnStretch(0, 1)
        grid.setColumnMinimumWidth(1, _FIELD_WIDTH_COMPACT if self._compact else _FIELD_WIDTH_DESKTOP); self._rule_a_grids.append(grid)
        for r_i, (label_text, field_widget) in enumerate(rows):
            if label_text: grid.addWidget(_lbl(str(label_text), t["sub"], rich="<" in str(label_text)), r_i, 0, _ALIGN_LV)
            grid.addWidget(field_widget, r_i, 1, _ALIGN_LV)
        vl.addWidget(body)
        return wrap, header

    def _build(self, form) -> None:
        t = get_theme()
        self.setStyleSheet(f"OptimizationPage {{ background: {t['canvas']}; border: none; }}")
        op_v = QVBoxLayout(self); op_v.setContentsMargins(0, 0, 0, 0); op_v.setSpacing(0)

        self._opt_status_badge = QPushButton("空闲"); self._opt_status_badge.setFixedHeight(28); self._opt_status_badge.setCursor(Qt.CursorShape.PointingHandCursor); self._opt_status_badge.clicked.connect(self._open_status_menu)
        sec_qss = _sec_btn_qss(t)
        self.resume_button = _mk_btn("继续已有任务…", sec_qss, ico=icon("play", t["sub"]), tip="读取 optimization.json，在新目录继续；使用保存的工况和搜索设置。", slot=self.resume)
        self.pause_button = _mk_btn("暂停并保存", sec_qss, enabled=False, slot=self.pause)
        self.cancel_button = _mk_btn("取消", sec_qss, enabled=False, tip="请求优雅取消当前搜索（保留已算样本）", slot=self.cancel)
        pri_qss = f"QPushButton {{ background: {t['primary_bg']}; color: {t['primary_fg']}; border: none; border-radius: {RADIUS_BTN}px; padding: 0 13px; font-size: 12.5px; font-weight: 600; }} QPushButton:hover {{ background: {t['primary_hover']}; }} QPushButton:disabled {{ background: {t['border']}; color: {t['tert']}; }}"
        self.start_button = _mk_btn("启动搜索  Ctrl+↵", pri_qss, ico=icon("play", t["primary_fg"]), tip="启动多工况连续场搜索 (Ctrl+Enter)", slot=self.start)

        for attr, text, slot in (("export_pareto_button", "导出 Pareto 数据", self.export_pareto_data), ("load_button", "载入所选方案", self.load_selected), ("export_geometry_button", "导出所选方案建模坐标", self.export_geometry)):
            b = QPushButton(text, self); b.setEnabled(False); b.clicked.connect(slot); b.hide(); setattr(self, attr, b)
        self.status = QLabel("空闲 — 配置参数后点击启动"); self.status.setWordWrap(True); self.status.hide()
        self.summary_banner = QLabel(""); self.summary_banner.setWordWrap(True); self.summary_banner.hide()

        self.stack = QStackedWidget(); self.stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding); self.stack.setStyleSheet("background: transparent;"); op_v.addWidget(self.stack, 1)

        p1, p1v = _box(margins=(20, 16, 20, 16), spacing=12, bg=t["canvas"])
        ready_card = _CrispPanel(radius=11.0, bg_key="panel"); ready_card.setMinimumWidth(460); ready_card.setMaximumWidth(520)
        rc_lay = QVBoxLayout(ready_card); rc_lay.setContentsMargins(24, 22, 24, 22); rc_lay.setSpacing(8)
        self._ready_title = _lbl("多工况连续场优化", t["fg"], 14, 600)
        self._ready_desc = _lbl("在右侧「搜索配置」检查器设置工况、算法预算与 L / t 连续场范围，点击页首「启动搜索」开始评估，或点击「继续已有任务…」恢复检查点。", t["sub"], 12.5, wrap=True, w=440)
        self._ready_desc.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)
        self._ready_card = ready_card; rc_lay.addWidget(self._ready_title); rc_lay.addWidget(self._ready_desc); self._sync_ready_card_height()
        p1v.addStretch(2); p1v.addWidget(ready_card, 0, Qt.AlignmentFlag.AlignHCenter); p1v.addStretch(2)
        zone_grid, zone_card = collapsible_section(p1v, "算例计算分区（不参与优化搜索）", form.theme.style("T_NEUTRAL"), form.theme.style("F_NEUTRAL"), expanded=False)
        zone_grid.addWidget(form._zone_panel, 0, 0, 1, 2); form.chk_zones.toggled.connect(zone_card._set_expanded); self.stack.addWidget(p1)

        p2, p2v = _box(margins=(20, 16, 20, 16), spacing=14, bg=t["canvas"])
        def _mk_kpi(caption: str) -> tuple[QFrame, QLabel, QLabel]:
            card = _CrispPanel(radius=10.0, bg_key="panel"); card.setFixedHeight(78)
            cl = QVBoxLayout(card); cl.setContentsMargins(14, 10, 14, 10); cl.setSpacing(2)
            cap, val = _lbl(caption, t["sub"], 11, 600), _lbl("—", t["fg"], 20, 600, tnum=True)
            cl.addWidget(cap); cl.addWidget(val); return card, val, cap
        kpi_grid = QGridLayout(); kpi_grid.setSpacing(12)
        card_gen, self.kpi_gen, _ = _mk_kpi("已评估候选 / 预算")
        card_q, self.kpi_q, self.kpi_q_caption = _mk_kpi("最大换热提升 [%]")
        card_dp, self.kpi_dp, self.kpi_dp_caption = _mk_kpi("最小相对压降 [1]")
        card_eta, self.kpi_eta, _ = _mk_kpi("剩余时间")
        for r, c, w in ((0, 0, card_gen), (0, 1, card_q), (1, 0, card_dp), (1, 1, card_eta)): kpi_grid.addWidget(w, r, c)
        p2v.addLayout(kpi_grid)
        self.progress_bar = QProgressBar(); self.progress_bar.setFixedHeight(6); self.progress_bar.setTextVisible(False); self.progress_bar.setRange(0, 100); self.progress_bar.setValue(0)
        self.progress_bar.setStyleSheet(f"QProgressBar {{ background: {t['sunken']}; border: 1px solid {t['border']}; border-radius: 3px; }} QProgressBar::chunk {{ background: {t['accent']}; border-radius: 3px; }}")
        self.progress_bar.hide(); p2v.addWidget(self.progress_bar)
        self.live_details = _lbl("", t["fg"], 12.5, wrap=True, plain=True); self.live_details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        p2v.addWidget(self.live_details); p2v.addStretch(1); self.stack.addWidget(p2)

        p3, p3v = _box(bg=t["canvas"])
        self._result_pill = _OptPillIsland(("Pareto 前沿", "尺寸 / 壁厚场", "三维场"), self)
        self._result_pill.set_tab_enabled(1, False); self._result_pill.set_tab_enabled(2, False); self._result_pill.hide()
        self._result_body_stack = QStackedWidget(); self._result_body_stack.setStyleSheet("background: transparent;")
        self.pareto_view = self.pareto_canvas = ParetoView(tokens=t)
        self.field_canvas = MatplotlibCanvas(1, 1, figsize=(10.5, 6.8)); self.field_canvas.fig.clear(); self.field_canvas.fig.set_layout_engine("compressed")
        self.volume_host, volume_layout = _box(spacing=4, bg=t["canvas"])
        volume_layout.addWidget(_lbl("连续设计场预览 · 可旋转、缩放和切片 · L / t 参数分布", t["sub"], 12, wrap=True, pad="padding: 4px 14px;"))
        self.volume_placeholder = _lbl("选择三维连续场后可查看体视图", t["sub"], 12.5, wrap=True, align=Qt.AlignmentFlag.AlignCenter)
        volume_layout.addWidget(self.volume_placeholder, 1)
        tabs = QTabWidget(); tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding); tabs.setMinimumHeight(320); tabs.tabBar().hide()
        tabs.setStyleSheet(f"QTabWidget::pane {{ border: none; background: {t['canvas']}; }}")
        for w, title in ((self.pareto_canvas, "Pareto 前沿"), (self.field_canvas, "尺寸 / 壁厚场"), (self.volume_host, "三维场")): tabs.addTab(w, title)
        tabs.setTabEnabled(1, False); tabs.setTabEnabled(2, False); self.result_tabs = tabs
        self._result_pill.current_changed.connect(self._on_result_pill_changed); tabs.currentChanged.connect(self._on_result_tab_changed)
        self._result_body_stack.addWidget(tabs)
        self._failed_card_host = self._build_failed_card(t); self._result_body_stack.addWidget(self._failed_card_host)
        p3v.addWidget(self._result_body_stack, 1); self.stack.addWidget(p3)

        self._build_config_drawer(form, t)
        self._selected_drawer_body, sel_lay = _box()
        self._parametric_status_banner = QFrame(); self._parametric_status_banner.setStyleSheet("background: transparent; border: none;")
        pb_lay = QVBoxLayout(self._parametric_status_banner); pb_lay.setContentsMargins(16, 10, 16, 6); pb_lay.setSpacing(3)
        self.parametric_status_badge = QLabel(""); self.parametric_status_badge.setWordWrap(True)
        self.parametric_tolerance_label = _lbl("", t["sub"], 11, wrap=True)
        pb_lay.addWidget(self.parametric_status_badge); pb_lay.addWidget(self.parametric_tolerance_label)
        self._parametric_action_bar, pa_lay = _box(margins=(0, 4, 0, 0), spacing=6)
        cb_qss, btn_qss = _combo_qss(t, "11.5px", "2px 6px"), _sec_btn_qss(t, border_key="border", pad="0 8px", size="11.5px")
        sel_row = QHBoxLayout(); sel_row.setContentsMargins(0, 0, 0, 0); sel_row.setSpacing(6)
        for attr, stretch in (("parametric_cond_combo", 2), ("parametric_grid_combo", 1)):
            cb = QComboBox(); cb.setMinimumWidth(0); cb.setFixedHeight(26); cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon); cb.setStyleSheet(cb_qss)
            setattr(self, attr, cb); sel_row.addWidget(cb, stretch)
        self.parametric_cond_combo.currentIndexChanged.connect(self._refresh_parametric_grid_selector); pa_lay.addLayout(sel_row)
        act_row = QHBoxLayout(); act_row.setContentsMargins(0, 0, 0, 0); act_row.setSpacing(6)
        self.fine_check_button = _mk_btn("单点细网复核", btn_qss, h=28, enabled=False, slot=self.run_single_fine_check); self.fine_check_button.setMinimumWidth(0)
        self.parametric_load_button = _mk_btn("载入三维算例", btn_qss, h=28, enabled=False, slot=self.load_selected); self.parametric_load_button.setMinimumWidth(0)
        act_row.addWidget(self.fine_check_button, 1); act_row.addWidget(self.parametric_load_button, 1); pa_lay.addLayout(act_row)
        self._parametric_action_bar.hide(); pb_lay.addWidget(self._parametric_action_bar); self._parametric_status_banner.hide(); sel_lay.addWidget(self._parametric_status_banner)

        self.selected_panel = SelectedDesignPanel(None, tokens=t)
        self.selected_panel.load_requested.connect(lambda _idx: self.load_selected())
        self.selected_panel.export_requested.connect(lambda _idx: self.export_geometry())
        self.selected_panel.front_item_selected.connect(self.select_design); sel_lay.addWidget(self.selected_panel)
        self._parametric_details_host, self._parametric_details_layout = _box(); self._parametric_details_host.hide(); sel_lay.addWidget(self._parametric_details_host)

        self._failed_candidates_box, fc_lay = _box()
        self._failed_band_header = BandHeader("失败候选", count=0, collapsible=True, expanded=True, tokens=t); fc_lay.addWidget(self._failed_band_header)
        self._failed_list_wrap, self._failed_list_layout = _box(margins=(16, 6, 16, 8), spacing=4)
        self.failed_detail_label = _lbl("", t["sub"], 11.5, wrap=True, plain=True, pad="padding: 6px 16px 10px 16px;")
        self.failed_detail_label.setMinimumWidth(0); self.failed_detail_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum); self.failed_detail_label.hide()
        fc_lay.addWidget(self._failed_list_wrap); fc_lay.addWidget(self.failed_detail_label)
        self._failed_band_header.clicked.connect(self._toggle_failed_list); self._failed_candidates_box.hide()
        sel_lay.addWidget(self._failed_candidates_box); sel_lay.addStretch(1)
        form.combo_dim.currentIndexChanged.connect(self.refresh_setup); form.chk_zones.toggled.connect(self._zone_changed)

    def _build_failed_card(self, t: dict[str, Any]) -> QWidget:
        holder, hl = _box(margins=(24, 16, 24, 24), bg=t["canvas"])
        box, v = _box(spacing=12)
        self._fail_card_icon = QLabel(); self._fail_card_icon.setFixedSize(30, 30); self._fail_card_icon.setStyleSheet("background: transparent;")
        self._fail_card_icon_tone = "err"; self._set_fail_card_icon("err"); v.addWidget(self._fail_card_icon, 0, Qt.AlignmentFlag.AlignHCenter)
        self._fail_card_title = _lbl("搜索没有开始", t["fg"], 16, 600, align=Qt.AlignmentFlag.AlignHCenter); v.addWidget(self._fail_card_title)
        card = _CrispPanel(radius=11.0, bg_key="panel"); card.setFixedWidth(540); card.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        cl = QGridLayout(card); cl.setContentsMargins(20, 16, 20, 16); cl.setHorizontalSpacing(18); cl.setVerticalSpacing(9); cl.setColumnMinimumWidth(0, 64); cl.setColumnStretch(1, 1)
        self._fail_cond_val, self._fail_stage_val, self._fail_reason_val = QLabel("—"), QLabel("—"), QLabel("—")
        row_labels = []
        for r_i, (k, val_lbl, is_err) in enumerate((("工况", self._fail_cond_val, False), ("失败阶段", self._fail_stage_val, False), ("原因", self._fail_reason_val, True))):
            kl = _lbl(k, t["sub"], 12.5, 500, w=64); row_labels.append(kl)
            val_lbl.setWordWrap(True); val_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop); val_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
            if is_err: val_lbl.setTextFormat(Qt.TextFormat.RichText)
            val_lbl.setStyleSheet(f"color: {t['err'] if is_err else t['fg']}; font-size: 12.5px; font-weight: {500 if is_err else 400}; background: transparent;")
            cl.addWidget(kl, r_i, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft); cl.addWidget(val_lbl, r_i, 1)
        self._fail_row_labels = tuple(row_labels); v.addSpacing(2); v.addWidget(card, 0, Qt.AlignmentFlag.AlignHCenter); v.addSpacing(4)
        btn_row = QHBoxLayout(); btn_row.setContentsMargins(0, 0, 0, 0); btn_row.setSpacing(10); btn_row.addStretch(1)
        btn_qss = _sec_btn_qss(t, radius=RADIUS_INPUT, pad="0 12px", size="12px")
        btn_row.addWidget(_mk_btn("编辑公共工况", btn_qss, h=28, ico=icon("sliders", t["sub"]), slot=self.edit_common_settings))
        self._fail_open_dir_btn = _mk_btn("打开输出目录", btn_qss, h=28, ico=icon("folder-open", t["sub"]), slot=self._open_output_dir)
        btn_row.addWidget(self._fail_open_dir_btn); btn_row.addStretch(1); v.addLayout(btn_row)
        hl.addStretch(2); hl.addWidget(box, 0, Qt.AlignmentFlag.AlignHCenter); hl.addStretch(3)
        return holder

    def _build_config_drawer(self, form, t: dict[str, Any]) -> None:
        self._config_drawer_body, v = _box()
        v.addWidget(BandHeader("优化模式", first=True, collapsible=False, tokens=t))
        mode_wrap, mw_lay = _box(margins=(16, 8, 16, 8))
        self.mode_selector = _SegmentedChoice((("参数优化 (3D)", "parametric"), ("连续场 (D1)", "continuous")))
        self.mode_selector.set_value("continuous"); self.mode_selector.value_changed.connect(self._on_mode_changed)
        mw_lay.addWidget(self.mode_selector); v.addWidget(mode_wrap)

        pub_header = BandHeader("公共工况", first=False, collapsible=False, actions=(("编辑", self.edit_common_settings),), tokens=t)
        self.edit_common_button = pub_header._action_buttons[0]; v.addWidget(pub_header)
        pub_block, pub_grid = _box(QGridLayout, (16, 4, 16, 6))
        pub_grid.setHorizontalSpacing(10); pub_grid.setVerticalSpacing(0); pub_grid.setColumnStretch(0, 1); pub_grid.setColumnMinimumWidth(1, _FIELD_WIDTH_DESKTOP); self._rule_a_grids.append(pub_grid)
        self._pub_topo_val, self._pub_dom_val, self._pub_fluid_val, self._pub_drag_val = (_lbl("—", t["fg"], 12.5, h=28, pad="padding-left: 8px;", tnum=True) for _ in range(4))
        for r_i, (k, val_lbl) in enumerate((("拓扑", self._pub_topo_val), ("计算域", self._pub_dom_val), ("流体", self._pub_fluid_val), ("阻力口径", self._pub_drag_val))):
            pub_grid.addWidget(_lbl(k, t["sub"], 12.5, h=28), r_i, 0, _ALIGN_LV); pub_grid.addWidget(val_lbl, r_i, 1, _ALIGN_LV)
        v.addWidget(pub_block)
        self.public_summary = QLabel(); self.public_summary.setTextFormat(Qt.TextFormat.PlainText); self.public_summary.hide()

        self._d1_config_container, d1_v = _box()
        self._cond_header = BandHeader("工况", collapsible=False, count=1, actions=(("使用当前", self.use_current_condition), ("导入 JSON…", self.import_conditions)), tokens=t)
        d1_v.addWidget(self._cond_header)
        cond_table_wrap, ct_lay = _box(margins=(16, 8, 16, 6))
        self._cond_table_box = _CrispPanel(radius=7.0, bg_key="canvas"); self._cond_table_layout = QVBoxLayout(self._cond_table_box); self._cond_table_layout.setContentsMargins(1, 1, 1, 1); self._cond_table_layout.setSpacing(0)
        ct_lay.addWidget(self._cond_table_box); d1_v.addWidget(cond_table_wrap)

        cond_extra, ce_grid = _box(QGridLayout, (16, 2, 16, 10))
        ce_grid.setHorizontalSpacing(10); ce_grid.setVerticalSpacing(6); ce_grid.setColumnStretch(0, 1); ce_grid.setColumnMinimumWidth(1, _FIELD_WIDTH_DESKTOP); self._rule_a_grids.append(ce_grid)
        self._objective_val = _lbl("当前工况", t["fg"], 12.5, pad="padding-left: 8px;")
        self.depth_label = _lbl("二维深度", t["sub"], 12.5)
        self.depth = UnitLineEdit(form.le_Lz.text(), unit="m", display_unit="mm", display_scale=1000.0)
        self.depth.setFixedHeight(28); self.depth.setFixedWidth(_FIELD_WIDTH_DESKTOP); self.depth.setAlignment(_ALIGN_LV)
        self.depth.setStyleSheet(f"QLineEdit {{ background: {t['inp_bg']}; color: {t['inp_fg']}; border: 1px solid {t['inp_border']}; border-radius: {RADIUS_INPUT}px; padding: 2px 8px; font-size: 12.5px; }} QLineEdit:focus {{ border: 1.5px solid {t['inp_focus']}; }}")
        self.depth.setToolTip("物理厚度用于 kg/s 与二维单位深度流量换算；不改变二维网格。"); self._rule_a_fields.append(self.depth)
        for r_i, (lw, fw) in enumerate(((_lbl("目标", t["sub"], 12.5), self._objective_val), (self.depth_label, self.depth))):
            ce_grid.addWidget(lw, r_i, 0, _ALIGN_LV); ce_grid.addWidget(fw, r_i, 1, _ALIGN_LV)
        d1_v.addWidget(cond_extra)
        self.condition_summary = QLabel(); self.condition_summary.setWordWrap(True); self.condition_summary.hide()

        spin_qss = _spin_qss(t)
        self.method = QComboBox()
        for label, key in (("qLogNEHVI", "qlognehvi"), ("qLogNParEGO", "qlognparego"), ("qLogNEI · 芯体减重", "qlognei"), ("Sobol", "sobol")): self.method.addItem(label, key)
        self.method.setFixedHeight(28); self.method.setFixedWidth(_FIELD_WIDTH_DESKTOP); self.method.setStyleSheet(_combo_qss(t))
        self.method.currentIndexChanged.connect(self.refresh_setup); self._rule_a_fields.append(self.method)

        self.parameters: dict[str, QSpinBox] = {}; method_rows: list[tuple[Any, QWidget]] = [("方法", self.method)]
        for key, label, low, high, default in (("n_init", "初始候选", 1, 256, 16), ("n_iter", "迭代轮数", 0, 200, 8), ("q_batch", "每轮候选", 1, 8, 1), ("seed", "随机种子", 0, 9999, 0)):
            spin = QSpinBox(); spin.setRange(low, high); spin.setValue(default); spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setFixedHeight(28); spin.setFixedWidth(_FIELD_WIDTH_DESKTOP); spin.setAlignment(_ALIGN_LV); spin.setStyleSheet(spin_qss); _enable_tnum(spin)
            spin.valueChanged.connect(self.refresh_setup); self.parameters[key] = spin; self._rule_a_fields.append(spin); method_rows.append((label, spin))
        self._max_eval_val = _lbl("—", t["fg"], 12.5, 500, pad="padding-left: 8px;", tnum=True); method_rows.append(("最多评估", self._max_eval_val))
        d1_v.addWidget(self._make_rule_a_section("方法与预算", method_rows)[0])
        self.eval_preview = QLabel(); self.eval_preview.setWordWrap(True); self.eval_preview.hide()

        def _mk_bound(lo: float, hi: float, val: float, step: float) -> QDoubleSpinBox:
            ds = QDoubleSpinBox(); ds.setRange(lo, hi); ds.setValue(val); ds.setSingleStep(step); ds.setDecimals(2); ds.setSuffix(" mm")
            ds.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons); ds.setFixedHeight(28); ds.setFixedWidth((_FIELD_WIDTH_DESKTOP - 6) // 2)
            ds.setAlignment(_ALIGN_LV); ds.setStyleSheet(spin_qss); _enable_tnum(ds); ds.valueChanged.connect(self.refresh_setup); return ds

        self.bounds = {"L_min": _mk_bound(TRAIN_L[0], TRAIN_L[1], TRAIN_L[0], 0.5), "L_max": _mk_bound(TRAIN_L[0], TRAIN_L[1], TRAIN_L[1], 0.5), "t_min": _mk_bound(TRAIN_T[0], TRAIN_T[1], TRAIN_T[0], 0.05), "t_max": _mk_bound(TRAIN_T[0], TRAIN_T[1], TRAIN_T[1], 0.05)}

        def _make_pair(widgets: tuple[QWidget, ...], gap: int = 6) -> QWidget:
            w, hl = _box(QHBoxLayout, spacing=gap); w.setFixedWidth(_FIELD_WIDTH_DESKTOP)
            for child in widgets: hl.addWidget(child, 1)
            self._pair_containers.append((w, widgets)); return w

        pair_head, ph_lay = _box(QHBoxLayout, (2, 0, 0, 0), 6); pair_head.setFixedWidth(_FIELD_WIDTH_DESKTOP)
        for cap in ("最小", "最大"): ph_lay.addWidget(_lbl(cap, t["tert"], 11, 500), 1)
        self._rule_a_fields.append(pair_head)

        self.controls: dict[str, QSpinBox] = {}
        self._ctrl_row, ctrl_lay = _box(QHBoxLayout, spacing=4); self._ctrl_row.setFixedWidth(_FIELD_WIDTH_DESKTOP)
        for axis in "xyz":
            edit = QSpinBox(); edit.setRange(1, 99); edit.setValue(3); edit.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            edit.setFixedHeight(28); edit.setAlignment(_ALIGN_LV); edit.setStyleSheet(spin_qss); edit.setToolTip("1 点为该轴恒定；2 点线性；更多点使用当前样条阶数。")
            _enable_tnum(edit); edit.valueChanged.connect(self.refresh_setup); self.controls[axis] = edit; ctrl_lay.addWidget(edit, 1)
        self._rule_a_fields.append(self._ctrl_row)
        self._ctrl_label = self.control_z_label = _lbl(f"控制点 {SYM['x']} / {SYM['y']} / {SYM['z']}", t["sub"], 12.5, rich=True)
        space_sec, _ = self._make_rule_a_section(
            "搜索空间", [("", pair_head), (f"胞元 {SYM['L']}", _make_pair((self.bounds["L_min"], self.bounds["L_max"]))), (f"壁厚 {SYM['t']}", _make_pair((self.bounds["t_min"], self.bounds["t_max"])))],
            actions=(("预览", lambda: self.show_field_preview()), ("恢复均匀", self.clear_continuous_field)),
        )
        self._rule_a_grids[-1].addWidget(self._ctrl_label, 3, 0, _ALIGN_LV); self._rule_a_grids[-1].addWidget(self._ctrl_row, 3, 1, _ALIGN_LV)
        self.field_layout = _lbl("", t["tert"], 11, wrap=True, pad="padding: 0 16px 4px 16px;")
        self.selected_field = _lbl("", t["sub"], 11, wrap=True, pad="padding: 0 16px 10px 16px;")
        for w in (space_sec, self.field_layout, self.selected_field): d1_v.addWidget(w)
        v.addWidget(self._d1_config_container)

        self.parametric_config = ParametricConfigWidget(form, self._config_drawer_body)
        self.parametric_config.changed.connect(self.fit_requested.emit)
        self.parametric_config.notice_emitted.connect(lambda title, detail, kind: self._report_notice(title, detail, kind=kind))
        self.parametric_config.hide(); v.addWidget(self.parametric_config); v.addStretch(1); self._apply_field_widths()

    def _rebuild_condition_table(self) -> None:
        t, lay = get_theme(), self._cond_table_layout
        _clear_layout(lay)
        hdr = QFrame(); hdr.setFixedHeight(25)
        hdr.setStyleSheet(f"background: {t['sunken']}; border: none; border-top-left-radius: {RADIUS_INPUT}px; border-top-right-radius: {RADIUS_INPUT}px;")
        hl = QHBoxLayout(hdr); hl.setContentsMargins(10, 0, 10, 0); hl.setSpacing(4); hl.addWidget(_lbl("名称", t["sub"], 11, 600), 1)
        for ch in (f"{SYM['m_A']} [kg/s]", f"{SYM['m_B']} [kg/s]"): hl.addWidget(_lbl(ch, t["sub"], 11, 600, rich=True, align=_ALIGN_RV, w=74))
        lay.addWidget(hdr)
        rows_data: list[tuple[str, float | None, float | None]] = []
        if self.conditions:
            rows_data = [("当前工况" if r["condition_id"] == "current" else str(r["condition_id"]), r.get("mass_flow_A_kg_s"), r.get("mass_flow_B_kg_s")) for r in self.conditions]
        else:
            f, mfs = self._form, {"A": None, "B": None}
            if f.combo_dim.currentIndex() == 1:
                for s in "AB":
                    if hasattr(f, f"combo_inlet_mode{s}") and getattr(f, f"combo_inlet_mode{s}").currentIndex() == 1:
                        try: mfs[s] = float(getattr(f, f"le_mass_flow{s}").text())
                        except ValueError: mfs[s] = None
            rows_data.append(("当前工况", mfs["A"], mfs["B"]))
        self._cond_header.set_count(len(rows_data))
        for cid, ma, mb in rows_data:
            lay.addWidget(_Hairline()); rw, rl = _box(QHBoxLayout, (10, 0, 10, 0), 4); rw.setFixedHeight(26)
            rl.addWidget(_lbl(cid, t["fg"], 12, 500), 1)
            for val in (ma, mb): rl.addWidget(_lbl(f"{val:.4f}" if isinstance(val, (int, float)) and isfinite(val) else "—", t["fg"], 12, align=_ALIGN_RV, w=74, tnum=True))
            lay.addWidget(rw)

    def _on_result_pill_changed(self, idx: int) -> None: self.result_tabs.setCurrentIndex(idx)
    def _on_result_tab_changed(self, idx: int) -> None: self._result_pill.set_current_index(idx, emit=False); self.show_field_volume()

    def capture_case(self):
        config = config_from_window(self._form, strict=True)
        return config if config.is_3d else replace(config, geometry=replace(config.geometry, Lz_m=study.positive_number(self.depth.text(), "2D total-flow depth [m]")))

    def field_spec(self):
        from scipy.stats import qmc
        from tm1.physical_models.continuous_field import decision_bounds, decision_dim
        w, c = self.bounds, self.controls
        spec: dict[str, Any] = dict(n_ctrl_x=c["x"].value(), n_ctrl_y=c["y"].value(), symmetric_y=False, spline_order=2, L_bounds=[w["L_min"].value(), w["L_max"].value()], t_bounds=[w["t_min"].value(), w["t_max"].value()])
        if self._form.combo_dim.currentIndex() == 1: spec["n_ctrl_z"] = c["z"].value()
        count = decision_dim(spec["n_ctrl_x"], spec["n_ctrl_y"], False, n_ctrl_z=spec.get("n_ctrl_z"))
        if count > qmc.Sobol.MAXDIM: raise ValueError(f"当前控制点包含 {count} 个变量；优化初始化最多支持 {qmc.Sobol.MAXDIM} 个")
        low, high = decision_bounds(spec["n_ctrl_x"], spec["n_ctrl_y"], False, spec["L_bounds"], spec["t_bounds"], n_ctrl_z=spec.get("n_ctrl_z"))
        ZoneInputConfig(enabled=True, axis="continuous", config={**spec, "x_decision": ((low + high) / 2).tolist()}).validate()
        return spec

    def import_conditions(self):
        from PySide6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(self, "导入优化工况表", "", "JSON (*.json)")
        if not path: return
        try:
            with open(path, encoding="utf-8") as source:
                payload = json.load(source); rows = study.validate_condition_table(payload)
                from tm1.applications.gui.ui.window_config import fluid_types_from_window
                from tm1.model_configs.model_parameters import air_pressure_limit_error_zh
                fluids = fluid_types_from_window(self._form)
                study.validate_condition_air_pressures(rows, fluids["A"], fluids["B"], error_text=air_pressure_limit_error_zh)
        except (OSError, ValueError, TypeError) as exc:
            self._report_notice("工况导入失败", str(exc), kind="err"); return
        self._action_notice, self.conditions, self.mass_requirements = None, rows, deepcopy(payload.get("mass_requirements"))
        if self.mass_requirements is not None: self.method.setCurrentIndex(self.method.findData("qlognei"))
        elif self.method.currentData() == "qlognei": self.method.setCurrentIndex(self.method.findData("qlognehvi"))
        self.refresh_setup(); msg = f"已导入 {len(rows)} 个工况：{Path(path).name}"
        self.status.setText(msg); self._opt_status_badge.setToolTip(msg); self._notify_shell()

    def use_current_condition(self):
        self.conditions = self.mass_requirements = None
        if self.method.currentData() == "qlognei": self.method.setCurrentIndex(self.method.findData("qlognehvi"))
        self.refresh_setup()

    def is_parametric_mode(self) -> bool: return self.mode_selector.current_value() == "parametric"
    def set_optimization_mode(self, mode: str) -> None: self.mode_selector.set_value(mode)

    def _on_mode_changed(self, mode: str) -> None:
        is_param = mode == "parametric"
        self._d1_config_container.setVisible(not is_param); self.parametric_config.setVisible(is_param)
        if is_param:
            self._ready_title.setText("参数化三维贝叶斯优化")
            self._ready_desc.setText("在右侧「搜索配置」检查器设置目标模式、1–4 个工况限值与 2–8 维参数空间，点击页首「启动搜索」开始评估，或点击「继续已有任务…」恢复检查点。")
            self.start_button.setToolTip("启动参数化三维贝叶斯优化 (Ctrl+Enter)")
        else:
            self._ready_title.setText("多工况连续场优化")
            self._ready_desc.setText("在右侧「搜索配置」检查器设置工况、算法预算与 L / t 连续场范围，点击页首「启动搜索」开始评估，或点击「继续已有任务…」恢复检查点。")
            self.start_button.setToolTip("启动多工况连续场搜索 (Ctrl+Enter)")
        self._sync_ready_card_height(); self.fit_requested.emit(); self._notify_shell()

    def _sync_ready_card_height(self) -> None:
        self._ready_desc.ensurePolished()
        if (need_h := self._ready_desc.heightForWidth(max(1, self._ready_desc.width() or 440))) > 0:
            self._ready_desc.setMinimumHeight(need_h); self._ready_desc.updateGeometry(); self._ready_card.adjustSize()

    def capture_study(self):
        state: dict[str, Any] = {
            "optimization_controls": {a: e.value() for a, e in self.controls.items()},
            "optimization_bounds": {n: [self.bounds[f"{n}_{e}"].value() for e in ("min", "max")] for n in ("L", "t")},
            "optimization_parametric": {"mode": self.mode_selector.current_value(), **self.parametric_config.capture_state()},
        }
        if self.conditions is not None: state["optimization_conditions"] = deepcopy(self.conditions)
        if self.mass_requirements is not None: state["optimization_mass_requirements"] = deepcopy(self.mass_requirements)
        return state

    def restore_study(self, preset, *, partial=False):
        self.conditions, self.mass_requirements = deepcopy(preset.get("optimization_conditions")), deepcopy(preset.get("optimization_mass_requirements"))
        if self.mass_requirements is not None:
            if not partial or self.method.currentData() not in ("qlognei", "sobol"): self.method.setCurrentIndex(self.method.findData("qlognei"))
        elif self.method.currentData() == "qlognei": self.method.setCurrentIndex(self.method.findData("qlognehvi"))
        controls, bounds = preset.get("optimization_controls", {}), preset.get("optimization_bounds", {"L": TRAIN_L, "t": TRAIN_T})
        for axis, edit in self.controls.items(): edit.setValue(controls.get(axis, 3))
        for name in ("L", "t"):
            for end, val in zip(("min", "max"), bounds[name]): self.bounds[f"{name}_{end}"].setValue(val)
        if isinstance(param_draft := preset.get("optimization_parametric"), dict):
            self.parametric_config.restore_state(param_draft); self.mode_selector.set_value(str(param_draft.get("mode", "continuous")))
        elif not partial: self.mode_selector.set_value("continuous")
        self.refresh_setup()

    def edit_common_settings(self):
        form = self._form
        if form.appearance.is_focused(): form.appearance.toggle_focus()
        form.workbench.switch_tab("layout")
        if not form.appearance.is_drawer_open(): form.appearance.set_drawer_open(True)
        form.inspector_drawer.setFocus()

    def _zone_changed(self, enabled):
        if not enabled: self._form._continuous_field_spec = None
        self.refresh_setup()

    def clear_continuous_field(self):
        self._form._continuous_field_spec = None; self._form.chk_zones.setChecked(False); self.refresh_setup()

    @Slot()
    def refresh_setup(self):
        form = self._form; is_3d = form.combo_dim.currentIndex() == 1
        raw_lengths = [form.le_L.text(), form.le_H.text()] + ([form.le_Lz.text()] if is_3d else [])
        grids = [form.le_Nx.text(), form.le_Ny.text()] + ([form.le_Nz.text()] if is_3d else [])
        mm_parts = []
        for s in raw_lengths:
            try: v = float(s) * 1e3; mm_parts.append(f"{v:g}" if isfinite(v) else "—")
            except (TypeError, ValueError): mm_parts.append("—")
        fa, fb = form.combo_fluidA.currentText().strip(), form.combo_fluidB.currentText().strip()
        fluid_a, fluid_b = _FLUID_LABELS.get(fa.lower(), fa or "—"), _FLUID_LABELS.get(fb.lower(), fb or "—")
        self._pub_topo_val.setText(form.combo_tpms.currentText() or "—")
        self._pub_dom_val.setText(f"{f' {TIMES} '.join(mm_parts)} mm · {'3D' if is_3d else '2D'}")
        self._pub_fluid_val.setText(f"{fluid_a} / {fluid_b}")
        self._pub_drag_val.setText("实验标定" if (form.combo_df_mode.currentData() if hasattr(form, "combo_df_mode") else "cfd_smooth") == "experimental" else "CFD 光滑壁面")
        self.public_summary.setText(f"公共工况 · {form.combo_tpms.currentText()} · {fluid_a} / {fluid_b}\n计算域 {' × '.join(raw_lengths)} m · 网格 {' × '.join(grids)} · 材料、端口与求解设置沿用当前算例")
        self.depth.setVisible(not is_3d); self.depth_label.setVisible(not is_3d); self.controls["z"].setVisible(is_3d)
        self._ctrl_label.setText(f"控制点 {SYM['x']} / {SYM['y']} / {SYM['z']}" if is_3d else f"控制点 {SYM['x']} / {SYM['y']}")
        counts = [self.controls[a].value() for a in ("xyz" if is_3d else "xy")]
        fields = sum(self.bounds[f"{n}_min"].value() != self.bounds[f"{n}_max"].value() for n in ("L", "t"))
        self.field_layout.setText(f"{' × '.join(map(str, counts))} · {fields * int(np.prod(counts))} 个变量 · {'XYZ' if is_3d else 'XY'} 连续场")
        rows, requirements = self.conditions, self.mass_requirements; n = len(rows) if rows else 1
        obj_word = format_objective_summary(n, "mass_requirements" if requirements else "mean", imported=bool(rows))
        self._objective_val.setText(obj_word)
        self.condition_summary.setText(f"目标：{obj_word} · {'、'.join(r['condition_id'] for r in rows)}" if rows else f"目标：{obj_word} · 窗口输入；总流量按实际入口速度分布与孔隙率积分换算")
        self._rebuild_condition_table()
        p = self.parameters; budget = p["n_init"].value() + p["n_iter"].value() * p["q_batch"].value(); max_eval = (budget + 1) * n
        self._max_eval_val.setText(f"{max_eval} 次")
        obj_txt = (f"目标：芯体质量最小；所有工况满足换热与两侧压降要求\n实体密度 {requirements['solid_density_kg_m3']:g} kg/m³\n" + ("本任务允许 Nu-Re 外推；结果保留超范围记录\n" if requirements.get("allow_nu_re_extrapolation") else "")) if requirements else "目标：平均换热增益最大，相对压降最小\n"
        self.eval_preview.setText(f"{obj_txt}{budget} 个候选 + 1 个均匀基准，最多 {max_eval} 次 {'3D' if is_3d else '2D'} 工况求解")
        spec = form._continuous_field_spec
        self.selected_field.setText(f"当前计算使用完整 {'XYZ' if 'n_ctrl_z' in spec else 'XY'} 连续场" if spec else "当前计算未加载优化连续场")
        form.zone_table.setEnabled(spec is None); form.combo_zone_axis.setEnabled(spec is None); self.fit_requested.emit()

    def is_idle(self) -> bool: return self._study_key is None and not self._exports and not self._launching
    def has_active_job(self) -> bool: return self._study_key is not None or self._launching
    def has_active_job_for_dir(self, directory: Path | str | None) -> bool:
        return self.has_active_job() and (directory is None or self._active_study_dir is None or Path(directory).resolve() == self._active_study_dir.resolve())
    def can_pause_active_job(self) -> bool: return self._study_key is not None and self._active_job_kind != "fine_check"
    def shows_result_pill(self) -> bool: return self.stack.currentIndex() == 2 and not is_parametric_report(self.report)

    def _set_busy(self, busy: bool) -> None:
        for w, en in ((self.start_button, not busy), (self.resume_button, not busy), (self.mode_selector, not busy), (self.cancel_button, busy), (self.pause_button, busy and self._active_job_kind != "fine_check")): w.setEnabled(en)
        if busy:
            self.fine_check_button.setEnabled(False); self.parametric_load_button.setEnabled(False); self.export_pareto_button.setEnabled(False)
        else: self._sync_parametric_actions()
        self.activity_changed.emit(); self._notify_shell()

    def _selected_parametric_row(self) -> dict[str, Any] | None:
        if not is_parametric_report(self.report) or self.selected_index is None: return None
        history = self.report.get("history") or ()
        return row if 0 <= self.selected_index < len(history) and isinstance(row := history[self.selected_index], dict) and row.get("status") == "completed" else None

    @staticmethod
    def _elide_condition_labels(cids: list[str], max_len: int = 22) -> list[str]:
        head, tail = (max_len - 1) // 2, max_len - 1 - (max_len - 1) // 2
        raw = [c if len(c) <= max_len else f"{c[:head]}…{c[-tail:]}" for c in cids]
        if len(set(raw)) == len(raw): return raw
        counts: dict[str, int] = {}
        for lbl in raw: counts[lbl] = counts.get(lbl, 0) + 1
        reserved, used, out, next_num = {lbl for lbl, n in counts.items() if n == 1}, set(), [], 1
        for cid, lbl in zip(cids, raw):
            if counts[lbl] == 1 and lbl not in used: out.append(lbl); used.add(lbl); continue
            while True:
                suffix = f"#{next_num}"; next_num += 1; keep = max(4, max_len - len(suffix) - 1); h2, t2 = keep // 2, keep - keep // 2
                cand = f"{cid[:h2]}…{cid[-t2:]}{suffix}" if len(cid) + len(suffix) > max_len else f"{cid}{suffix}"
                if cand not in used and cand not in reserved: out.append(cand); used.add(cand); break
        return out

    def _populate_parametric_actions(self, report: dict[str, Any], row: dict[str, Any]) -> None:
        prev_cid = self.parametric_cond_combo.currentData(); self.parametric_cond_combo.blockSignals(True); self.parametric_cond_combo.clear()
        cids = [str(cond.get("condition_id") or "") for cond in (report.get("conditions") or ()) if cond.get("condition_id")]
        for cid, disp in zip(cids, self._elide_condition_labels(cids)):
            self.parametric_cond_combo.addItem(disp, cid); self.parametric_cond_combo.setItemData(self.parametric_cond_combo.count() - 1, cid, Qt.ItemDataRole.ToolTipRole)
        if prev_cid is not None and (idx := self.parametric_cond_combo.findData(prev_cid)) >= 0: self.parametric_cond_combo.setCurrentIndex(idx)
        self.parametric_cond_combo.blockSignals(False); self._refresh_parametric_grid_selector(); self._parametric_action_bar.show(); self._sync_parametric_actions()

    def _refresh_parametric_grid_selector(self, *_args) -> None:
        row, cid = self._selected_parametric_row(), self.parametric_cond_combo.currentData()
        self.parametric_cond_combo.setToolTip(str(cid or ""))
        self.parametric_grid_combo.blockSignals(True); self.parametric_grid_combo.clear()
        if has_completed_fine_grid(self.report, row, cid): self.parametric_grid_combo.addItem("细网", "fine")
        self.parametric_grid_combo.addItem("粗网", "coarse"); self.parametric_grid_combo.setCurrentIndex(0); self.parametric_grid_combo.blockSignals(False)
        self._sync_parametric_actions()

    def _sync_parametric_actions(self) -> None:
        if not is_parametric_report(self.report):
            self._parametric_action_bar.hide()
            usable = isinstance(self.report, dict) and self.report.get("status") != "running" and any(isinstance(r, dict) and r.get("status") == "completed" for r in (self.report.get("history") or ()))
            self.export_pareto_button.setEnabled(self.is_idle() and usable); return
        idle, has_dir, row = self.is_idle(), self.last_output_dir is not None, self._selected_parametric_row()
        if self._active_job_kind != "fine_check": self.fine_check_button.setText("单点细网复核")
        self.fine_check_button.setEnabled(idle and has_dir and not self.has_active_job_for_dir(self.last_output_dir) and can_run_single_fine_check(self.report, row))
        self.parametric_load_button.setEnabled(idle and has_dir and row is not None and self.parametric_cond_combo.count() > 0)
        self.export_pareto_button.setEnabled(idle and has_dir and self._plotted_count > 0)

    def seed_from_quick_design(self, seed: QuickToBoSeed) -> bool:
        if self._form._close_pending: return False
        if not self.is_idle(): self._report_notice("无法转入参数优化", "当前优化任务仍在运行，请等待结束后再转入。", kind="warn"); return False
        self.parametric_config.validate_quick_seed_compatibility(self.capture_case(), seed); self.parametric_config.apply_quick_seed(seed); self.set_optimization_mode("parametric")
        if self._shell_attached: self._form.workbench.switch_tab("pareto"); self._form.appearance.select_drawer_tab("opt", 0, open_drawer=True)
        self._report_notice("已转入参数优化", "已填入快速设计初值、搜索范围与换算压降上限（Q_min 已留空）。", kind="ok"); return True

    @Slot()
    def run_single_fine_check(self) -> None:
        if self._form._close_pending or self.has_active_job() or self.last_output_dir is None: return
        row = self._selected_parametric_row()
        if not can_run_single_fine_check(self.report, row) or self.has_active_job_for_dir(self.last_output_dir): return
        study_dir, design_id = Path(self.last_output_dir), int(row["index"])
        q_tol, dp_tol = read_fine_check_tolerances(self.report)
        args: dict[str, Any] = {"study_dir": str(study_dir), "mode": "single", "design_index": design_id, "fine_metric_tol": q_tol, "fine_dp_metric_tol": dp_tol}
        if type(rev := self.report.get("recommendation_revision")) is int and rev >= 0: args["expected_revision"] = rev
        self._launching, self._action_notice, self._active_job_kind, self._active_study_dir, self._fine_check_design_id = True, None, "fine_check", study_dir, design_id
        self._stop_requested = self._pause_requested = False; self._set_busy(True)
        try:
            self._study_key = uuid4().hex; self.fine_check_button.setText("复核中…"); self._status_kind, self._status_short = "run", "细网复核中…"
            self.status.setText(f"方案 #{design_id} 单点细网复核中…")
            self._form.worker_link.submit_job(self._study_key, "optimization.fine_check", args, self._form.run_control.cpu_threads)
        except Exception as exc:
            self._study_key = self._active_job_kind = self._active_study_dir = self._fine_check_design_id = None
            self.fine_check_button.setText("单点细网复核"); self._status_kind, self._status_short = "err", "复核失败"
            self._report_notice("单点细网复核启动失败", str(exc), kind="err")
        finally:
            self._launching = False; self._set_busy(False) if self._study_key is None else self._notify_shell()

    def set_stage(self, key: str, state: str) -> None:
        if state == "active": self.stack.setCurrentIndex({"config": 0, "running": 1, "result": 2}[key])

    @Slot()
    def _fit_page(self) -> None:
        if self.stack.currentIndex() == 0 and self._shell_attached: self._form.appearance.select_drawer_tab("opt", 0)
        self.fit_requested.emit(); QTimer.singleShot(0, self, self.fit_requested.emit)

    def _set_kpi(self, *, gen, best_q, best_dp, eta) -> None:
        self.kpi_gen.setText(str(gen))
        self.kpi_q.setText(f"{best_q:.3g}" if isinstance(best_q, (int, float)) else str(best_q))
        self.kpi_dp.setText(f"{best_dp:.4g}" if isinstance(best_dp, (int, float)) else str(best_dp))
        self.kpi_eta.setText(str(eta))

    def _capture_input(self):
        return study.study_arguments(self.capture_case(), self.conditions, self.field_spec(), self.method.currentData(), **{k: e.value() for k, e in self.parameters.items()}, mass_requirements=self.mass_requirements)

    @Slot()
    def start_continuous(self) -> None:
        if not self.is_idle(): return
        if self.is_parametric_mode(): self.set_optimization_mode("continuous")
        self.start(force_mode="continuous")

    @Slot()
    def start(self, *, resume_file=None, force_mode: str | None = None):
        if self._form._close_pending or self._study_key is not None or self._launching: return
        self._launching = self._awaiting_first_update = True; self._action_notice = None; self._active_job_kind = "study" if resume_file is None else "resume"; self._set_busy(True)
        try:
            if resume_file is None:
                route = "optimization.study"
                use_param = (force_mode == "parametric") if force_mode is not None else self.is_parametric_mode()
                args = self.parametric_config.build_study_arguments(self.capture_case()) if use_param else self._capture_input()
                method, count, dimension = args["method"], (len(args["conditions"]) if args["conditions"] else 1), (3 if use_param or "n_ctrl_z" in args["field_spec"] else 2)
            else:
                route = "optimization.resume"; saved = read_record(Path(resume_file).with_name("optimization-input.json"))["body"]
                method, count, dimension, args = saved["method"], saved["condition_count"], saved["dimension"], dict(checkpoint_file=str(resume_file))
            if self._form._close_pending: return
            self.active_directory = self._active_study_dir = optimization_output_dir() / f'{method}_{time.strftime("%Y%m%d_%H%M%S")}_{uuid4().hex[:6]}'
            args["output_dir"] = str(self.active_directory); self._study_key = uuid4().hex
            self._pending_update = self._live_update = None; self._stop_requested = self._pause_requested = False; self._last_drawn = -1
            self.live_details.setText("正在准备工况；首次提案完成后可估算剩余时间。"); self.live_details.setToolTip("")
            self._set_kpi(gen="starting", best_q="—", best_dp="—", eta="—"); self.progress_bar.show(); self.progress_bar.setValue(0)
            self.set_stage("config", "done"); self.set_stage("running", "active"); self.set_stage("result", "idle"); self.summary_banner.hide()
            self._status_kind, self._status_short = "run", "搜索中…"; self.status.setText(f"{method} · {count} 个工况 · {dimension}D")
            self._form.worker_link.submit_job(self._study_key, route, args, self._form.run_control.cpu_threads)
        except Exception as exc:
            self._study_key = self._active_job_kind = self._active_study_dir = self.active_directory = None; self._awaiting_first_update = False
            self._status_kind, self._status_short = "err", "启动失败"; self._report_notice("启动失败", str(exc), kind="err")
            self.set_stage("running", "idle"); self.set_stage("config", "active")
        finally:
            self._launching = False
            if self._study_key is None: self._awaiting_first_update = False; self._set_busy(False)
            else: self._live_timer.start(); self._notify_shell()

    def cancel(self):
        if self._study_key is not None:
            self._stop_requested = True; self._form.worker_link.job_action(self._study_key, "cancel")
            self._status_kind, self._status_short = "warn", "正在取消"; self.status.setText("正在取消；等待当前数值步骤结束并保存记录"); self._notify_shell()

    def pause(self):
        if self._study_key is not None:
            self._pause_requested = True; self._form.worker_link.job_action(self._study_key, "pause"); self.pause_button.setEnabled(False)
            self._status_kind, self._status_short = "warn", "正在暂停"; self.status.setText("正在暂停；等待保存原生检查点和搜索记录"); self._notify_shell()

    def resume(self):
        from PySide6.QtWidgets import QFileDialog
        if filename := QFileDialog.getOpenFileName(self, "继续已有优化任务", str(optimization_output_dir()), "Optimization checkpoint (optimization.json)")[0]: self.start(resume_file=filename)

    @Slot(int)
    def _progress(self, percent: int) -> None:
        if not self._form._close_pending: self.progress_bar.setValue(percent)

    @Slot(str, object)
    def _job_snapshot(self, key, snapshot):
        if key != self._study_key and key not in self._exports: return
        if snapshot["state"] in ("submitted", "starting", "running"):
            for event in snapshot["latest"].values(): self._job_event(key, event)
        else: self._job_state(key, snapshot)

    @Slot(str, object)
    def _job_event(self, key, event):
        if key == self._study_key and event["type"] == "progress": self._progress(event["data"]["percent"])
        elif key == self._study_key and event["type"] == "update":
            data = event["data"]
            if self._form._close_pending or data["report_rev"] < self._last_drawn: return
            if self._pending_update is None or data["report_rev"] >= self._pending_update[1]["report_rev"]:
                self._pending_update = (event["job_id"], data); self._update_timer.start()
        elif event["type"] == "state" and (key == self._study_key or key in self._exports): self._job_state(key, event["data"])

    @Slot()
    def _apply_update(self):
        if self._pending_update is None or self._form._close_pending: return
        job_id, data = self._pending_update; self._pending_update = None
        if data["report_rev"] > self._last_drawn:
            try: report = read_record(self._form.worker_link.store / job_id / data["report_file"])["body"]
            except FileNotFoundError: return
            self._awaiting_first_update = False; self.last_output_dir = self.active_directory
            self.show_pareto(report, running=True); self._last_drawn = data["report_rev"]
        state = dict(data, report=self.report); self._live_update = (state, time.monotonic()); self.show_live_update(state)

    def _draw_live(self):
        if self._form._close_pending or self._live_update is None: return
        state, received = self._live_update
        if state["report"]["status"] == "running":
            delta, eta = time.monotonic() - received, state["eta_s"]
            self.show_live_update(dict(state, elapsed_s=state["elapsed_s"] + delta, eta_s=max(0.0, eta - delta) if eta is not None else None))

    @Slot(str, object)
    def _action_error(self, key, error):
        if key == self._study_key and not self._form._close_pending: self._report_notice("优化控制失败", error["message"], kind="err")

    @Slot(str, object)
    def _job_error(self, key, error): self._job_state(key, dict(state="failed", error=error, outputs={}))

    def _job_state(self, key, data):
        if data["state"] not in ("completed", "failed", "paused", "cancelled", "interrupted"): return
        problem, error = data["error"], ""
        if problem is not None:
            details = problem["details"]
            msg = f"{details['type']}: {problem['message']}" if "type" in details else problem["message"]
            error = "\n".join((msg, *details.get("notes", ())))
        if key in self._exports:
            index = self._exports.pop(key)
            if not self._exports: self._sync_parametric_actions()
            if not self._form._close_pending:
                self._report_notice("建模坐标导出失败", error, kind="err") if error else self._report_notice(f"已导出方案 {index}", data["outputs"]["directory"], kind="ok")
            self.activity_changed.emit(); return
        if key != self._study_key: return
        was_fc, fc_dir, fc_id = self._active_job_kind == "fine_check", self._active_study_dir, self._fine_check_design_id
        received_update = self._pending_update is not None or self._last_drawn >= 0
        self._study_key = self._active_job_kind = self._active_study_dir = self._fine_check_design_id = self._pending_update = self._live_update = None
        self._live_timer.stop(); self._update_timer.stop(); self._awaiting_first_update = False
        directory, self.active_directory = self.active_directory, None
        if was_fc:
            if not self._form._close_pending: self._handle_fine_check_terminal(data, problem, error, fc_dir, fc_id)
            self._set_busy(False); return
        if not self._form._close_pending:
            report = None
            if filename := data["outputs"].get("report"):
                try: saved = read_record(filename)["body"]
                except (OSError, ValueError, KeyError) as failure: error = "\n".join(filter(None, (error, f"读取优化记录失败：{type(failure).__name__}: {failure}")))
                else:
                    if saved["status"] != "running": report, directory = saved, Path(filename).parent
                    elif data["state"] == "failed" and received_update:
                        self.last_output_dir = Path(filename).parent
                        if render_error := self.show_pareto(saved, running=True): error = f"{error}\nPareto 绘图失败：{render_error}"
            self._terminal(report, error, directory)
        self._set_busy(False)

    def _reload_parametric_study(self, study_dir: Path, reselect_id: int | None) -> bool:
        try: saved = read_record(study_dir / "optimization.json")["body"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._status_kind, self._status_short = "err", "读取失败"
            self._report_notice("读取优化记录失败", f"{type(exc).__name__}: {exc}（已保留当前已加载版本）", kind="err"); return False
        self.last_output_dir = study_dir; self.show_pareto(saved)
        if reselect_id is not None and reselect_id in self._id_to_pos: self.select_design(reselect_id)
        return True

    def _handle_fine_check_terminal(self, data, problem, error, study_dir: Path | None, design_id: int | None) -> None:
        self.fine_check_button.setText("单点细网复核"); state = data.get("state")
        if state == "completed":
            report_file = (data.get("outputs") or {}).get("report")
            target_dir = Path(report_file).parent if report_file else study_dir
            if target_dir is None: self._status_kind, self._status_short = "err", "复核失败"; self._report_notice("单点细网复核失败", "未返回优化记录路径，已保留当前已加载版本。", kind="err")
            elif self._reload_parametric_study(target_dir, design_id): self._report_notice("单点细网复核完成", f"已更新方案 #{design_id} 细网复核结果。", kind="ok")
            return
        if state == "cancelled": self._status_kind, self._status_short = "warn", "复核已取消"; self._report_notice("细网复核已取消", "已保留原优化结果。", kind="warn"); return
        if isinstance(problem, dict) and problem.get("code") == "optimization.stale_recommendation":
            if study_dir is None: self._status_kind, self._status_short = "err", "读取失败"; self._report_notice("读取优化记录失败", "缺少研究目录，无法重载最新记录（已保留当前已加载版本）。", kind="err")
            elif self._reload_parametric_study(study_dir, design_id): self._report_notice("已重载最新记录", "检测到更新的推荐版本，迟到细网结果未覆盖当前结果，已重载最新记录。", kind="warn")
            return
        self._status_kind, self._status_short = "err", "复核失败"; self._report_notice("单点细网复核失败", error or "细网复核未完成", kind="err")

    def _terminal(self, report, error, directory):
        if report is not None:
            self.last_output_dir = directory; render_error = self.show_pareto(report)
            self.status.setText(f"{self.summary_banner.text()}{f' · {error}' if error else ''} · {directory}")
            if error:
                notice = f"{error}\n{render_error}" if render_error else error
                self._action_notice = ReadoutNotice("运行中止 · Pareto 绘图失败" if render_error else "运行中止", notice, kind="err")
                if self._shell_attached: self._form.dialogs.notify(notice, kind="error")
                self._notify_shell()
            return
        label = "ERROR" if error else "已取消"
        text = f"ERROR: {error} · 输出目录：{directory}" if error else "已取消 · 工况准备结束，尚未启动优化搜索"
        self._status_kind, self._status_short = ("err", "运行失败") if error else ("warn", "已取消")
        self._action_notice = ReadoutNotice("运行失败" if error else "已取消", str(error) if error else "工况准备结束，尚未启动优化搜索", kind="err" if error else "warn")
        self.status.setText(text); self._opt_status_badge.setToolTip(text); self._set_kpi(gen=label, best_q="—", best_dp="—", eta="—")
        self.set_stage("running", "idle"); self.set_stage("config", "active")
        if self._shell_attached and error: self._form.dialogs.notify(text, kind="error")
        self._notify_shell()

    def _objective_kpis(self, report, rows):
        constrained = "mass_requirements" in report
        cap_q, cap_dp = ("最小合格芯体质量 [kg]", "满足全部约束的候选数") if constrained else ("最大换热提升 [%]", "最小相对压降 [1]")
        if policy := _research_policy_label(report): cap_q = ("最小达标芯体质量 [kg]" if constrained else cap_q) + f"（{policy}）"
        self.kpi_q_caption.setText(cap_q); self.kpi_dp_caption.setText(cap_dp)
        if constrained:
            return dict(best_q=min((r["objectives"]["core_mass_kg"] for r in rows if r.get("feasible") is True), default="—"), best_dp=report["n_feasible"])
        return dict(best_q=max((r["objectives"]["heat_gain_percent"] for r in rows), default="—"), best_dp=min((r["objectives"]["pressure_ratio"] for r in rows), default="—"))

    def show_live_update(self, update):
        report = self.report = update["report"]
        stage = {"baseline": "均匀基准", "initial": "初始候选", "model_fit": "拟合模型", "proposal": "选择候选", "evaluation": "候选计算", "fine_check": "细网终验", "finished": "搜索结束"}[report["stage"]]
        if (active := next((r for r in report["history"] if r["status"] == "running"), None)) is not None: stage += f' {active["index"] + 1}/{report["design_budget"]}'
        in_fc = is_parametric_report(report) and report.get("stage") == "fine_check"
        if in_fc or report["stage"] == "fine_check": self._status_short = "细网终验中…"
        if not in_fc and report["status"] != "running": stage = _termination_label(report)
        elif self._stop_requested: stage = "取消请求已收到；等待安全停止点 · " + stage
        elif self._pause_requested: stage = "暂停请求已收到；等待保存检查点 · " + stage
        self.status.setText(stage); usable = [r for r in report["history"] if r["status"] == "completed"]; eta = update["eta_s"]
        if is_parametric_report(report):
            live_p = parametric_live_summary(report); self.kpi_q_caption.setText(live_p["best_caption"]); self.kpi_dp_caption.setText(live_p["usable_caption"])
            self._set_kpi(gen=f'{report["n_evaluated"]}/{report["design_budget"]}', best_q=live_p["best_value"], best_dp=live_p["usable_value"], eta="细网复核中" if in_fc else (f"≈{eta / 60:.1f} min" if eta is not None else "采样中"))
            extra_param_lines = live_p["extra_lines"]
        else:
            self._set_kpi(gen=f'{report["n_evaluated"]}/{report["design_budget"]}', **self._objective_kpis(report, usable), eta=f"≈{eta / 60:.1f} min" if eta is not None else "采样中")
            extra_param_lines = []
        phases = {"input": "等待准备", "prepare": "前处理", "save_case": "保存输入", "comparison": "核对基准", "solve": "原生求解", "validate_result": "核对结果", "postprocess": "后处理", "save_result": "保存结果", "qualification": "资格检查", "reuse": "读取已有结果", None: "等待"}
        states = {"completed": "合格", "failed": "失败", "cancelled": "已取消", "paused": "已暂停", "not_run": "等待"}
        visible, reasons = update["conditions_visible"], update["reasons"]
        lines = [
            f'已评估 {report["n_evaluated"]}/{report["design_budget"]} · 数值合格 {update["n_usable"]} · 失败 {update["n_failed"]} · Pareto {update["n_pareto"]}',
            f'已用时 {update["elapsed_s"] / 60:.1f} min · 时间估算依据已完成的工况批次与提案',
            *extra_param_lines, *(f'{r["condition_id"]}：{states.get(r["status"], phases.get(r["stage"], r["stage"]))}' for r in visible),
        ]
        if update["conditions_total"] > len(visible): lines.append(f'另有 {update["conditions_total"] - len(visible)} 个工况')
        lines.extend(reasons[-2:]); self.live_details.setText("\n".join(lines)); self.live_details.setToolTip("\n".join(reasons))
        self.fit_requested.emit(); self._notify_shell()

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
                from .panel_vis_3d import ThreeDVisPanel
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

def _soft_break_tokens(text: str) -> str:
    return re.sub(r"[\x21-\x7e]{17,}", lambda m: "\u200b".join(m.group(0)[i:i + 16] for i in range(0, len(m.group(0)), 16)), text)

def _research_policy_label(report):
    labels = (["允许 Nu-Re 外推"] if report.get("mass_requirements", {}).get("allow_nu_re_extrapolation") else []) + ([f"允许低 Re 死角，单侧热量占比上限 {100 * report['max_low_re_heat_share']:g}%"] if report.get("allow_low_re_corners") else [])
    return "，".join(labels)

def _termination_label(report):
    label = {"completed": "完成", "cancelled": "已取消", "paused": "已暂停", "failed": "失败"}.get(report["status"], "运行中")
    if report["status"] == "completed" and report.get("stop_reason") == "mass_lower_bound": label += "：达到模型质量下界"
    if policy := _research_policy_label(report): label += f"（本任务{policy}）"
    return label
