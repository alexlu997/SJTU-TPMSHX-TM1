"""Parametric 3D Bayesian optimization configuration drawer widget."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import json
import math
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from tm1.applications.optimization import optimization_job as study
from tm1.applications.optimization.parametric_fine_check import (
    DEFAULT_K_FINE, DEFAULT_MAX_EXTRA_AFTER_FLIPS, MAX_EXTRA_AFTER_FLIPS, MAX_K_FINE,
)
from tm1.applications.optimization.parametric_objectives import (
    DEFAULT_SOLID_DENSITY_KG_M3, DEFAULT_SOLID_MATERIAL_LABEL, HEAT_AGGREGATION_MODES,
    MACRO_VARIABLES, OBJECTIVE_MODES, validate_objective_degrees_of_freedom,
)
from tm1.applications.optimization.parametric_space import ALL_PARAMETRIC_VARIABLES, PORT_VARIABLES, _SHANGHAI_PORT_RATIOS
from tm1.data_types.validator import temp_text_to_kelvin
from tm1.model_configs.model_parameters import air_max_pressure_pa, air_pressure_limit_error_zh
from tm1.postprocess.verification_policy import FINE_DP_METRIC_TOL, FINE_METRIC_TOL, PARAMETRIC_MAX_LOW_RE_HEAT_SHARE

from .colormap_popover import ToggleSwitch
from .inspector_drawer import BandHeader
from .parametric_opt_state import format_fine_check_tolerance_text
from .quick_design_panel import _SegmentedChoice
from .theme import RADIUS_INPUT, get_theme
from .window_config import fluid_types_from_window

_VAR_DEFAULTS = {
    "L_dom_m": ("长度 L", "m", 0.02, 5.0, 0.70, 1.30, 0.05, 3),
    "H_dom_m": ("高度 H", "m", 0.02, 5.0, 0.35, 0.65, 0.05, 3),
    "Lz_m": ("深度 Lz", "m", 0.02, 5.0, 0.35, 0.65, 0.05, 3),
    "L_cell_mm": ("胞元 L", "mm", 1.0, 50.0, 5.0, 8.0, 0.5, 2),
    "t_wall_mm": ("壁厚 t", "mm", 0.1, 5.0, 0.30, 0.60, 0.05, 2),
    "w_frac": ("端口宽比", "", 0.05, 0.90, 0.18, 0.28, 0.02, 3),
    "in_ctr_frac": ("入口中心", "", 0.05, 0.95, 0.65, 0.85, 0.02, 3),
    "out_ctr_frac": ("出口中心", "", 0.05, 0.95, 0.15, 0.35, 0.02, 3),
}
_DEFAULT_LIMITS = {"Q_min_W": "", "dP_A_max_Pa": "25000", "dP_B_max_Pa": "15000"}
_COND_SPECS = (
    ("mass_flow_A_kg_s", "mA [kg/s]", 0, 0), ("mass_flow_B_kg_s", "mB [kg/s]", 0, 1),
    ("T_in_A_K", "T_A [K]", 1, 0), ("T_in_B_K", "T_B [K]", 1, 1),
    ("P_in_A_Pa", "P_A [Pa]", 2, 0), ("P_in_B_Pa", "P_B [Pa]", 2, 1),
    ("dP_A_max_Pa", "dP_A 上限 [Pa]", 3, 0), ("dP_B_max_Pa", "dP_B 上限 [Pa]", 3, 1),
    ("Q_min_W", "Q_min [W] 可选", 4, 0),
)


def _parse_pos_float(text: str, label: str, *, allow_empty: bool = False) -> float | None:
    raw = str(text).strip()
    if not raw:
        if allow_empty:
            return None
        raise ValueError(f"{label}：请输入有限正数")
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"{label}：请输入有限正数") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{label}：请输入有限正数")
    return val


def validate_parametric_draft(draft: Any) -> None:
    """Validate persisted parametric draft fields inside a preset or session."""
    if not isinstance(draft, Mapping):
        raise ValueError("Invalid optimization_parametric draft.")
    for key, allowed in (("mode", ("continuous", "parametric")), ("objective_mode", OBJECTIVE_MODES), ("heat_aggregation", HEAT_AGGREGATION_MODES), ("envelope_mode", ("fixed", "variable"))):
        if key in draft and draft[key] not in allowed:
            raise ValueError(f"Unsupported parametric {key}: {draft[key]!r}")
    density = draft.get("solid_density_kg_m3", DEFAULT_SOLID_DENSITY_KG_M3)
    if isinstance(density, bool) or not isinstance(density, (int, float)) or not math.isfinite(density) or density <= 0:
        raise ValueError("Parametric solid_density_kg_m3 must be a positive finite number.")
    conds = draft.get("conditions")
    if conds is not None and (not isinstance(conds, list) or not (1 <= len(conds) <= 4)):
        raise ValueError("Parametric draft conditions must contain 1 to 4 rows.")
    fc = draft.get("fine_check")
    if fc is not None:
        if not isinstance(fc, Mapping):
            raise ValueError("Invalid parametric fine_check draft.")
        kf, ex = fc.get("k_fine", DEFAULT_K_FINE), fc.get("max_extra_after_flips", DEFAULT_MAX_EXTRA_AFTER_FLIPS)
        if type(kf) is not int or not (1 <= kf <= MAX_K_FINE) or type(ex) is not int or not (0 <= ex <= MAX_EXTRA_AFTER_FLIPS):
            raise ValueError("Invalid parametric fine_check limits.")


class _ConditionRowWidget(QFrame):
    """Compact inline editor for one parametric operating condition and its limits."""

    changed = Signal()
    remove_requested = Signal(object)

    def __init__(self, data: Mapping[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        t = get_theme()
        self.setStyleSheet(f"QFrame {{ background: {t['canvas']}; border: 1px solid {t['border']}; border-radius: {RADIUS_INPUT}px; }}")
        qss = f"QLineEdit {{ background: {t['inp_bg']}; color: {t['inp_fg']}; border: 1px solid {t['inp_border']}; border-radius: 4px; padding: 1px 5px; font-size: 11.5px; }} QLineEdit:focus {{ border: 1.5px solid {t['inp_focus']}; }}"
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(6)
        id_lbl = QLabel("工况 ID")
        id_lbl.setStyleSheet(f"color: {t['sub']}; font-size: 11px; border: none; background: transparent;")
        self.id_edit = QLineEdit(str(data.get("condition_id", "C1")))
        self.id_edit.setFixedHeight(24)
        self.id_edit.setStyleSheet(qss)
        self.id_edit.textChanged.connect(lambda _text: self.changed.emit())
        self.remove_btn = QPushButton("×")
        self.remove_btn.setFixedSize(22, 22)
        self.remove_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.remove_btn.setStyleSheet(f"QPushButton {{ background: transparent; color: {t['sub']}; border: none; font-size: 13px; }} QPushButton:hover {{ color: {t['err']}; }} QPushButton:disabled {{ color: {t['tert']}; }}")
        self.remove_btn.clicked.connect(lambda _=False: self.remove_requested.emit(self))
        for w, stretch in ((id_lbl, 0), (self.id_edit, 1), (self.remove_btn, 0)):
            top.addWidget(w, stretch)
        lay.addLayout(top)
        grid = QGridLayout()
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(4)
        self.fields: dict[str, QLineEdit] = {}
        for key, ph, r_i, c_i in _COND_SPECS:
            le = QLineEdit(str(data.get(key, "")))
            le.setPlaceholderText(ph)
            le.setToolTip(ph)
            le.setFixedHeight(24)
            le.setStyleSheet(qss)
            le.textChanged.connect(lambda _text: self.changed.emit())
            self.fields[key] = le
            grid.addWidget(le, r_i, c_i, 1, 2 if key == "Q_min_W" else 1)
        lay.addLayout(grid)

    def to_raw_dict(self) -> dict[str, str]:
        return {"condition_id": self.id_edit.text().strip(), **{k: e.text().strip() for k, e in self.fields.items()}}


class ParametricConfigWidget(QWidget):
    """Rule A configuration drawer body for optimization_parametric_v1 studies."""

    changed = Signal()
    notice_emitted = Signal(str, str, str)

    def __init__(self, form, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._form = form
        self._cond_rows: list[_ConditionRowWidget] = []
        self._uses_current_seed = True
        self._syncing_seed = False
        t = get_theme()
        self._qss = (
            f"QLineEdit, QAbstractSpinBox, QComboBox {{ background: {t['inp_bg']}; color: {t['inp_fg']}; border: 1px solid {t['inp_border']}; border-radius: {RADIUS_INPUT}px; padding: 2px 6px; font-size: 12px; }}"
            f"QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus {{ border: 1.5px solid {t['inp_focus']}; }}"
            "QAbstractSpinBox QLineEdit { border: none; padding: 0px; background: transparent; }"
            "QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { subcontrol-origin: border; width: 0px; height: 0px; border: none; }"
        )
        self._build(t)
        self.use_current_condition()
        self._sync_ui()

    def _lbl(self, text: str, *, muted: bool = False) -> QLabel:
        t = get_theme()
        lab = QLabel(text)
        lab.setWordWrap(True)
        lab.setStyleSheet(f"color: {t['tert'] if muted else t['sub']}; font-size: {11 if muted else 12}px; background: transparent; border: none;")
        return lab

    def _mk_combo(self, items: tuple[tuple[str, str], ...], slot) -> QComboBox:
        cb = QComboBox()
        for label, key in items:
            cb.addItem(label, key)
        cb.setFixedHeight(28)
        cb.setStyleSheet(self._qss)
        cb.currentIndexChanged.connect(slot)
        return cb

    def _mk_spin(self, lo: int, hi: int, val: int, slot, height: int = 28) -> QSpinBox:
        sp = QSpinBox()
        sp.setRange(lo, hi)
        sp.setValue(val)
        sp.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        sp.setFixedHeight(height)
        sp.setStyleSheet(self._qss)
        sp.valueChanged.connect(slot)
        return sp

    def _mk_dspin(self, lo: float, hi: float, val: float, step: float, dec: int, unit: str, slot, height: int = 24) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(dec)
        sp.setSingleStep(step)
        sp.setValue(val)
        if unit:
            sp.setSuffix(f" {unit}")
        sp.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        sp.setFixedHeight(height)
        sp.setStyleSheet(self._qss)
        sp.valueChanged.connect(slot)
        return sp

    def _mk_edit(self, text: str = "", placeholder: str = "", slot=None) -> QLineEdit:
        le = QLineEdit(text)
        le.setPlaceholderText(placeholder)
        le.setFixedHeight(28)
        le.setStyleSheet(self._qss)
        if slot is not None:
            le.textChanged.connect(slot)
        return le

    def _grid_box(self) -> tuple[QWidget, QGridLayout]:
        w = QWidget()
        g = QGridLayout(w)
        g.setContentsMargins(16, 8, 16, 10)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(6)
        g.setColumnStretch(1, 1)
        return w, g

    def _build(self, t: Mapping[str, Any]) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(BandHeader("目标与材料", collapsible=False, tokens=t))
        obj_body, obj_grid = self._grid_box()
        self.objective_mode = _SegmentedChoice((("Pareto 换热-压降", "pareto_q_dp"), ("最小质量", "min_mass"), ("最小体积", "min_volume")))
        self.objective_mode.value_changed.connect(self._on_objective_changed)
        self.heat_agg_label = self._lbl("换热汇总")
        self.heat_aggregation = self._mk_combo((("最弱工况 Q/Q_min", "worst_ratio"), ("多工况均值", "mean_ratio")), self._emit_changed)
        self.solid_density = self._mk_dspin(100.0, 30000.0, float(DEFAULT_SOLID_DENSITY_KG_M3), 50.0, 1, "kg/m³", self._emit_changed, height=28)
        self.material_label = self._mk_edit(DEFAULT_SOLID_MATERIAL_LABEL, slot=self._emit_changed)
        lim_pair = QWidget()
        lp = QHBoxLayout(lim_pair)
        lp.setContentsMargins(0, 0, 0, 0)
        lp.setSpacing(6)
        self.m_max_edit = self._mk_edit(placeholder="M_max [kg]", slot=self._emit_changed)
        self.v_max_edit = self._mk_edit(placeholder="V_max [m³]", slot=self._emit_changed)
        lp.addWidget(self.m_max_edit, 1)
        lp.addWidget(self.v_max_edit, 1)
        for r_i, (lw, fw) in enumerate(((self._lbl("目标模式"), self.objective_mode), (self.heat_agg_label, self.heat_aggregation), (self._lbl("实体密度"), self.solid_density), (self._lbl("材料标签"), self.material_label), (self._lbl("可选上限"), lim_pair))):
            obj_grid.addWidget(lw, r_i, 0)
            obj_grid.addWidget(fw, r_i, 1)
        root.addWidget(obj_body)

        self.cond_header = BandHeader("工况与限值 (1–4)", collapsible=False, count=1, actions=(("使用当前", self.use_current_condition), ("添加", self.add_condition_row), ("导入 JSON…", self.import_conditions_json)), tokens=t)
        self.add_cond_btn = self.cond_header._action_buttons[1]
        root.addWidget(self.cond_header)
        cond_wrap = QWidget()
        cw = QVBoxLayout(cond_wrap)
        cw.setContentsMargins(16, 8, 16, 8)
        cw.setSpacing(6)
        self._cond_rows_layout = QVBoxLayout()
        self._cond_rows_layout.setContentsMargins(0, 0, 0, 0)
        self._cond_rows_layout.setSpacing(6)
        cw.addLayout(self._cond_rows_layout)
        self.cond_hint = self._lbl(f"Q_min 须全有或全无（最小质量/体积必填）；空气入口绝压须低于 {air_max_pressure_pa() / 1e6:g} MPa。", muted=True)
        cw.addWidget(self.cond_hint)
        root.addWidget(cond_wrap)

        root.addWidget(BandHeader("搜索空间 (2–8 维)", collapsible=False, tokens=t))
        sp_body = QWidget()
        sp_lay = QVBoxLayout(sp_body)
        sp_lay.setContentsMargins(16, 8, 16, 10)
        sp_lay.setSpacing(6)
        sp_top = QGridLayout()
        sp_top.setHorizontalSpacing(8)
        sp_top.setVerticalSpacing(6)
        sp_top.setColumnStretch(1, 1)
        self.envelope_mode = _SegmentedChoice((("固定外形(默认)", "fixed"), ("可变外形(高级)", "variable")))
        self.envelope_mode.value_changed.connect(self._on_space_mode_changed)
        self.port_template = self._mk_combo((("全开口", "full_open"), ("上海错列", "shanghai_staggered"), ("自定义模板", "partial_template")), self._on_space_mode_changed)
        self.arrangement = self._mk_combo((("交叉流", "cross"), ("逆流", "counter")), self._emit_changed)
        for r_i, (cap, w) in enumerate((("外形策略", self.envelope_mode), ("端口模板", self.port_template), ("流动布置", self.arrangement))):
            sp_top.addWidget(self._lbl(cap), r_i, 0)
            sp_top.addWidget(w, r_i, 1)
        sp_lay.addLayout(sp_top)

        var_grid = QGridLayout()
        var_grid.setHorizontalSpacing(4)
        var_grid.setVerticalSpacing(4)
        self.var_checks: dict[str, QCheckBox] = {}
        self.var_bounds: dict[str, tuple[QDoubleSpinBox, QDoubleSpinBox]] = {}
        for row_i, key in enumerate(ALL_PARAMETRIC_VARIABLES):
            lbl, unit, l_lo, l_hi, d_lo, d_hi, step, dec = _VAR_DEFAULTS[key]
            chk = QCheckBox(lbl)
            chk.setChecked(key in ("L_cell_mm", "t_wall_mm"))
            chk.setStyleSheet(f"QCheckBox {{ color: {t['fg']}; font-size: 11.5px; }}")
            chk.toggled.connect(self._on_space_mode_changed)
            lo_sp, hi_sp = self._mk_dspin(l_lo, l_hi, d_lo, step, dec, unit, self._emit_changed), self._mk_dspin(l_lo, l_hi, d_hi, step, dec, unit, self._emit_changed)
            self.var_checks[key], self.var_bounds[key] = chk, (lo_sp, hi_sp)
            for col_i, w in enumerate((chk, lo_sp, hi_sp)):
                var_grid.addWidget(w, row_i, col_i)
        sp_lay.addLayout(var_grid)
        self.space_summary = self._lbl("", muted=True)
        sp_lay.addWidget(self.space_summary)
        root.addWidget(sp_body)

        root.addWidget(BandHeader("方法、外推与细网终验", collapsible=False, tokens=t))
        m_body, mg = self._grid_box()
        self.method = self._mk_combo((), self._emit_changed)
        mg.addWidget(self._lbl("算法"), 0, 0)
        mg.addWidget(self.method, 0, 1)
        self.parameters = {k: self._mk_spin(lo, hi, dv, self._sync_counts) for k, _, lo, hi, dv in (("n_init", "初始候选", 2, 256, 8), ("n_iter", "迭代轮数", 0, 200, 12), ("q_batch", "每轮候选", 1, 8, 1), ("seed", "随机种子", 0, 9999, 7))}
        for r_i, (k, cap) in enumerate((("n_init", "初始候选"), ("n_iter", "迭代轮数"), ("q_batch", "每轮候选"), ("seed", "随机种子")), start=1):
            mg.addWidget(self._lbl(cap), r_i, 0)
            mg.addWidget(self.parameters[k], r_i, 1)
        self.max_eval_val = QLabel("—")
        self.max_eval_val.setStyleSheet(f"color: {t['fg']}; font-size: 12px; font-weight: 500;")
        mg.addWidget(self._lbl("最多评估"), 5, 0)
        mg.addWidget(self.max_eval_val, 5, 1)
        self.sw_low_re, self.sw_df_speed, self.sw_cal_transfer = ToggleSwitch(False, tokens=t), ToggleSwitch(False, tokens=t), ToggleSwitch(True, tokens=t)
        for r_i, (sw, txt) in enumerate(((self.sw_low_re, "低 Re 死角（无 5% 上限，双侧显示）"), (self.sw_df_speed, "速度准备窗 (1c-A)"), (self.sw_cal_transfer, "标定迁移 (1a / 1b-C)")), start=6):
            sw.toggled.connect(self._emit_changed)
            mg.addWidget(self._lbl(txt), r_i, 0)
            mg.addWidget(sw, r_i, 1, Qt.AlignmentFlag.AlignRight)
        self.high_re_lock_label = QLabel("已禁用（不可开启）")
        self.high_re_lock_label.setStyleSheet(f"color: {t['warn']}; font-size: 11.5px; font-weight: 600; background: transparent;")
        mg.addWidget(self._lbl("高 Re 主流外推"), 9, 0)
        mg.addWidget(self.high_re_lock_label, 9, 1, Qt.AlignmentFlag.AlignRight)
        self.sw_fine_check = ToggleSwitch(True, tokens=t)
        self.sw_fine_check.toggled.connect(self._sync_ui)
        mg.addWidget(self._lbl("自动细网终验"), 10, 0)
        mg.addWidget(self.sw_fine_check, 10, 1, Qt.AlignmentFlag.AlignRight)
        self.spin_k_fine = self._mk_spin(1, MAX_K_FINE, DEFAULT_K_FINE, self._emit_changed, height=26)
        self.spin_max_extra = self._mk_spin(0, MAX_EXTRA_AFTER_FLIPS, DEFAULT_MAX_EXTRA_AFTER_FLIPS, self._emit_changed, height=26)
        mg.addWidget(self._lbl("代表点 k_fine (1–3)"), 11, 0)
        mg.addWidget(self.spin_k_fine, 11, 1)
        mg.addWidget(self._lbl("翻转补核 (0–2)"), 12, 0)
        mg.addWidget(self.spin_max_extra, 12, 1)
        self.fine_tol_label = self._lbl(f"终验容差：{format_fine_check_tolerance_text(None)}", muted=True)
        mg.addWidget(self.fine_tol_label, 13, 0, 1, 2)
        root.addWidget(m_body)
        self._rebuild_method_choices("pareto_q_dp")

    def _emit_changed(self, *_args) -> None:
        self._sync_counts()
        self.changed.emit()

    def _rebuild_method_choices(self, obj_mode: str) -> None:
        prev = self.method.currentData()
        self.method.blockSignals(True)
        self.method.clear()
        for label, key in ((("qLogNEHVI", "qlognehvi"), ("Sobol", "sobol")) if obj_mode == "pareto_q_dp" else (("qLogNEI", "qlognei"), ("Sobol", "sobol"))):
            self.method.addItem(label, key)
        self.method.setCurrentIndex(idx if (idx := self.method.findData(prev)) >= 0 else 0)
        self.method.blockSignals(False)

    def _on_objective_changed(self, mode: str) -> None:
        self._rebuild_method_choices(mode)
        self._sync_ui()
        self.changed.emit()

    def _on_space_mode_changed(self, *_args) -> None:
        self._sync_ui()
        self.changed.emit()

    def _sync_ui(self) -> None:
        show_agg = self.objective_mode.current_value() == "pareto_q_dp" and len(self._cond_rows) > 1
        self.heat_agg_label.setVisible(show_agg)
        self.heat_aggregation.setVisible(show_agg)
        fixed_env, partial = self.envelope_mode.current_value() == "fixed", self.port_template.currentData() == "partial_template"
        for key in ALL_PARAMETRIC_VARIABLES:
            chk, (lo_sp, hi_sp) = self.var_checks[key], self.var_bounds[key]
            locked = (key in MACRO_VARIABLES and fixed_env) or (key in PORT_VARIABLES and not partial)
            if locked:
                chk.blockSignals(True)
                chk.setChecked(False)
                chk.blockSignals(False)
            chk.setEnabled(not locked)
            active = chk.isChecked() and chk.isEnabled()
            lo_sp.setEnabled(active)
            hi_sp.setEnabled(active)
        fc_on = self.sw_fine_check.isChecked()
        self.spin_k_fine.setEnabled(fc_on)
        self.spin_max_extra.setEnabled(fc_on)
        self._sync_counts()

    def _sync_counts(self) -> None:
        n_c = len(self._cond_rows)
        self.cond_header.set_count(n_c)
        self.add_cond_btn.setEnabled(n_c < 4)
        for row in self._cond_rows:
            row.remove_btn.setEnabled(n_c > 1)
        n_v = len(self.active_variables())
        self.space_summary.setText(f"当前激活 {n_v} 维{'' if 2 <= n_v <= 8 else '（须选择 2–8 个变量）'}")
        b = self.parameters["n_init"].value() + self.parameters["n_iter"].value() * self.parameters["q_batch"].value()
        self.max_eval_val.setText(f"{b * max(1, n_c)} 次 ({b} 候选 × {max(1, n_c)} 工况)")

    def _dispose_row(self, row: _ConditionRowWidget) -> None:
        self._cond_rows_layout.removeWidget(row)
        row.hide()
        row.setParent(None)
        row.deleteLater()

    def _clear_condition_rows(self) -> None:
        for row in self._cond_rows:
            self._dispose_row(row)
        self._cond_rows.clear()

    def _append_condition_row(self, data: Mapping[str, Any]) -> None:
        if len(self._cond_rows) >= 4:
            return
        row = _ConditionRowWidget(data, self)
        row.changed.connect(self._on_condition_edited)
        row.remove_requested.connect(self._remove_condition_row)
        self._cond_rows.append(row)
        self._cond_rows_layout.addWidget(row)
        self._sync_ui()

    def _on_condition_edited(self) -> None:
        if not self._syncing_seed:
            self._uses_current_seed = False
        self._emit_changed()

    def _remove_condition_row(self, row: _ConditionRowWidget) -> None:
        if len(self._cond_rows) <= 1 or row not in self._cond_rows:
            return
        self._uses_current_seed = False
        self._cond_rows.remove(row)
        self._dispose_row(row)
        self._sync_ui()
        self.changed.emit()

    def _current_form_row(self, cid: str = "C1") -> dict[str, str]:
        f, unit = self._form, getattr(self._form, "_temp_unit", "K")
        t_a = temp_text_to_kelvin(str(f.le_TinA.text()), unit)
        t_b = temp_text_to_kelvin(str(f.le_TinB.text()), unit)
        return {
            "condition_id": cid, "T_in_A_K": str(t_a) if t_a.is_finite() else str(f.le_TinA.text()).strip(),
            "P_in_A_Pa": str(f.le_PinA.text()).strip(), "mass_flow_A_kg_s": str(f.le_mass_flowA.text()).strip() or "0.02",
            "T_in_B_K": str(t_b) if t_b.is_finite() else str(f.le_TinB.text()).strip(),
            "P_in_B_Pa": str(f.le_PinB.text()).strip(), "mass_flow_B_kg_s": str(f.le_mass_flowB.text()).strip() or "0.08", **_DEFAULT_LIMITS,
        }

    def sync_from_form_if_seeded(self) -> None:
        """Keep the initial single condition synchronized with the Case form until edited."""
        if not self._uses_current_seed or len(self._cond_rows) != 1:
            return
        self._syncing_seed = True
        try:
            row = self._cond_rows[0]
            fresh = self._current_form_row(row.id_edit.text().strip() or "C1")
            for k in ("T_in_A_K", "P_in_A_Pa", "mass_flow_A_kg_s", "T_in_B_K", "P_in_B_Pa", "mass_flow_B_kg_s"):
                row.fields[k].setText(fresh[k])
        finally:
            self._syncing_seed = False

    def use_current_condition(self) -> None:
        """Reset condition rows to one row populated from the active Case form."""
        self._syncing_seed = True
        try:
            self._clear_condition_rows()
            self._append_condition_row(self._current_form_row("C1"))
            self._uses_current_seed = True
        finally:
            self._syncing_seed = False
        self.changed.emit()

    def add_condition_row(self) -> None:
        """Append one editable condition row up to the 4-condition limit."""
        if len(self._cond_rows) >= 4:
            return
        self._uses_current_seed = False
        used, idx = {r.id_edit.text().strip() for r in self._cond_rows}, len(self._cond_rows) + 1
        while f"C{idx}" in used:
            idx += 1
        seed = self._cond_rows[-1].to_raw_dict() if self._cond_rows else self._current_form_row()
        seed["condition_id"] = f"C{idx}"
        self._append_condition_row(seed)
        self.changed.emit()

    def import_conditions_json(self) -> None:
        """Import 1 to 4 conditions and optional limits from a JSON file."""
        path, _ = QFileDialog.getOpenFileName(self, "导入参数优化工况表", "", "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as src:
                payload = json.load(src)
            if not isinstance(payload, dict) or "conditions" not in payload:
                raise ValueError("工况 JSON 须包含 conditions 列表")
            rows = study.validate_condition_table({"conditions": payload["conditions"]})
            if len(rows) > 4:
                raise ValueError("参数优化最多支持 4 个工况")
            fluids = fluid_types_from_window(self._form)
            study.validate_condition_air_pressures(rows, fluids["A"], fluids["B"], error_text=air_pressure_limit_error_zh)
            req_map = (payload.get("parametric_requirements") or {}).get("conditions") or {}
        except (OSError, ValueError, TypeError) as exc:
            self.notice_emitted.emit("工况导入失败", str(exc), "err")
            return
        self._uses_current_seed = False
        self._clear_condition_rows()
        for row in rows:
            lim = req_map.get(str(row["condition_id"])) if isinstance(req_map, Mapping) else None
            entry = {k: str(v) for k, v in row.items()}
            entry["Q_min_W"] = "" if not isinstance(lim, Mapping) or lim.get("Q_min_W") is None else str(lim["Q_min_W"])
            for k in ("dP_A_max_Pa", "dP_B_max_Pa"):
                entry[k] = str(lim[k]) if isinstance(lim, Mapping) and k in lim else _DEFAULT_LIMITS[k]
            self._append_condition_row(entry)
        self.notice_emitted.emit("工况导入成功", f"已导入 {len(rows)} 个参数优化工况", "ok")
        self.changed.emit()

    def active_variables(self) -> list[str]:
        """Return currently enabled and checked decision variable names."""
        return [k for k in ALL_PARAMETRIC_VARIABLES if self.var_checks[k].isEnabled() and self.var_checks[k].isChecked()]

    def _build_port_template(self) -> str | dict[str, Any]:
        kind = str(self.port_template.currentData() or "full_open")
        if kind != "partial_template":
            return kind
        return {"kind": "partial_template", "side_B": {"dir": 3 if self.arrangement.currentData() == "cross" else 1, **{k: float(v) for k, v in _SHANGHAI_PORT_RATIOS.items()}}}

    def build_study_arguments(self, config) -> dict[str, Any]:
        """Validate all drawer inputs and build a schema-valid optimization_parametric_v1 payload."""
        if not config.is_3d:
            raise ValueError("参数优化 (3D) 需要在算例页选择三维模式 (3D)")
        if config.zones.enabled:
            raise ValueError("参数优化 (3D) 使用均匀胞元几何，请先关闭连续场/分区开关")
        active = self.active_variables()
        if not (2 <= len(active) <= 8):
            raise ValueError(f"参数优化须激活 2–8 个决策变量，当前为 {len(active)} 个")
        validate_objective_degrees_of_freedom(self.objective_mode.current_value(), active)
        bounds: list[list[float]] = []
        for var in active:
            lo, hi = float(self.var_bounds[var][0].value()), float(self.var_bounds[var][1].value())
            if lo >= hi:
                raise ValueError(f"变量 {var} 的下界 ({lo:g}) 必须小于上界 ({hi:g})")
            bounds.append([lo, hi])
        cond_rows, req_conds, seen = [], {}, set()
        for idx, row_w in enumerate(self._cond_rows, start=1):
            raw = row_w.to_raw_dict()
            cid = raw["condition_id"]
            if not cid or cid in seen:
                raise ValueError(f"第 {idx} 行工况 ID 必须唯一且非空")
            seen.add(cid)
            cond_rows.append({"condition_id": cid, **{k: _parse_pos_float(raw[k], f"{cid}.{k}") for k in ("T_in_A_K", "P_in_A_Pa", "mass_flow_A_kg_s", "T_in_B_K", "P_in_B_Pa", "mass_flow_B_kg_s")}})
            lim: dict[str, Any] = {k: _parse_pos_float(raw[k], f"{cid}.{k}") for k in ("dP_A_max_Pa", "dP_B_max_Pa")}
            if (q_min := _parse_pos_float(raw["Q_min_W"], f"{cid}.Q_min_W", allow_empty=True)) is not None:
                lim["Q_min_W"] = q_min
            req_conds[cid] = lim
        study.validate_condition_air_pressures(cond_rows, config.fluid_A.type, config.fluid_B.type, error_text=air_pressure_limit_error_zh)
        space = {"variables": active, "bounds": bounds, "port_template": self._build_port_template(), "arrangement": str(self.arrangement.currentData() or "cross")}
        reqs: dict[str, Any] = {
            "objective_mode": self.objective_mode.current_value(), "heat_aggregation": str(self.heat_aggregation.currentData() or "worst_ratio"),
            "solid_density_kg_m3": float(self.solid_density.value()), "material_label": self.material_label.text().strip() or DEFAULT_SOLID_MATERIAL_LABEL, "conditions": req_conds,
        }
        if (m_max := _parse_pos_float(self.m_max_edit.text(), "M_max_kg", allow_empty=True)) is not None:
            reqs["M_max_kg"] = m_max
        if (v_max := _parse_pos_float(self.v_max_edit.text(), "V_max_m3", allow_empty=True)) is not None:
            reqs["V_max_m3"] = v_max
        kf, ex = int(self.spin_k_fine.value()), int(self.spin_max_extra.value())
        fc = {"enabled": bool(self.sw_fine_check.isChecked()), "k_fine": kf, "max_extra_after_flips": ex, "max_fine_checks": kf + ex, "fine_metric_tol": float(FINE_METRIC_TOL), "fine_dp_metric_tol": float(FINE_DP_METRIC_TOL)}
        return study.parametric_study_arguments(
            config, cond_rows, space, reqs, str(self.method.currentData()),
            self.parameters["n_init"].value(), self.parameters["n_iter"].value(), self.parameters["q_batch"].value(), self.parameters["seed"].value(),
            allow_low_re_corners=bool(self.sw_low_re.isChecked()), max_low_re_heat_share=float(PARAMETRIC_MAX_LOW_RE_HEAT_SHARE),
            allow_df_speed_admission=bool(self.sw_df_speed.isChecked()), allow_calibration_transfer=bool(self.sw_cal_transfer.isChecked()),
            allow_nu_re_extrapolation=False, fine_check=fc,
        )

    def capture_state(self) -> dict[str, Any]:
        """Serialize current parametric drawer draft fields for preset or session storage."""
        return {
            "objective_mode": self.objective_mode.current_value(), "heat_aggregation": str(self.heat_aggregation.currentData() or "worst_ratio"),
            "solid_density_kg_m3": float(self.solid_density.value()), "material_label": self.material_label.text().strip() or DEFAULT_SOLID_MATERIAL_LABEL,
            "M_max_kg": self.m_max_edit.text().strip(), "V_max_m3": self.v_max_edit.text().strip(),
            "conditions": [row.to_raw_dict() for row in self._cond_rows], "envelope_mode": self.envelope_mode.current_value(),
            "port_template": str(self.port_template.currentData() or "full_open"), "arrangement": str(self.arrangement.currentData() or "cross"),
            "active_variables": self.active_variables(), "bounds": {k: [float(lo.value()), float(hi.value())] for k, (lo, hi) in self.var_bounds.items()},
            "method": str(self.method.currentData() or "qlognehvi"), "parameters": {k: int(sp.value()) for k, sp in self.parameters.items()},
            "allow_low_re_corners": bool(self.sw_low_re.isChecked()), "allow_df_speed_admission": bool(self.sw_df_speed.isChecked()),
            "allow_calibration_transfer": bool(self.sw_cal_transfer.isChecked()),
            "fine_check": {"enabled": bool(self.sw_fine_check.isChecked()), "k_fine": int(self.spin_k_fine.value()), "max_extra_after_flips": int(self.spin_max_extra.value())},
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Restore parametric drawer draft fields from a validated state mapping."""
        validate_parametric_draft(state)
        self.objective_mode.set_value(str(state.get("objective_mode", "pareto_q_dp")))
        for cb, key, dv in ((self.heat_aggregation, "heat_aggregation", "worst_ratio"), (self.port_template, "port_template", "full_open"), (self.arrangement, "arrangement", "cross")):
            if (idx := cb.findData(state.get(key, dv))) >= 0:
                cb.setCurrentIndex(idx)
        self.solid_density.setValue(float(state.get("solid_density_kg_m3", DEFAULT_SOLID_DENSITY_KG_M3)))
        self.material_label.setText(str(state.get("material_label") or DEFAULT_SOLID_MATERIAL_LABEL))
        self.m_max_edit.setText(str(state.get("M_max_kg") or ""))
        self.v_max_edit.setText(str(state.get("V_max_m3") or ""))
        if isinstance(state.get("conditions"), list) and state["conditions"]:
            self._uses_current_seed = False
            self._clear_condition_rows()
            for row in deepcopy(state["conditions"])[:4]:
                self._append_condition_row(row)
        self.envelope_mode.set_value(str(state.get("envelope_mode", "fixed")))
        self._sync_ui()
        active_set = set(state.get("active_variables") or ("L_cell_mm", "t_wall_mm"))
        for k, chk in self.var_checks.items():
            if chk.isEnabled():
                chk.setChecked(k in active_set)
        for k, (lo_sp, hi_sp) in self.var_bounds.items():
            if isinstance(pair := (state.get("bounds") or {}).get(k), (list, tuple)) and len(pair) == 2:
                lo_sp.setValue(float(pair[0]))
                hi_sp.setValue(float(pair[1]))
        if (m_idx := self.method.findData(state.get("method"))) >= 0:
            self.method.setCurrentIndex(m_idx)
        for k, sp in self.parameters.items():
            if k in (state.get("parameters") or {}):
                sp.setValue(int(state["parameters"][k]))
        self.sw_low_re.setChecked(bool(state.get("allow_low_re_corners", False)))
        self.sw_df_speed.setChecked(bool(state.get("allow_df_speed_admission", False)))
        self.sw_cal_transfer.setChecked(bool(state.get("allow_calibration_transfer", True)))
        fc = state.get("fine_check") or {}
        self.sw_fine_check.setChecked(bool(fc.get("enabled", True)))
        self.spin_k_fine.setValue(int(fc.get("k_fine", DEFAULT_K_FINE)))
        self.spin_max_extra.setValue(int(fc.get("max_extra_after_flips", DEFAULT_MAX_EXTRA_AFTER_FLIPS)))
        self._sync_ui()
