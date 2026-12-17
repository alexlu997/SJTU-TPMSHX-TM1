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
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

from tm1.applications.optimization import optimization_job as study
from tm1.applications.optimization.parametric_fine_check import (
    DEFAULT_K_FINE, DEFAULT_MAX_EXTRA_AFTER_FLIPS, MAX_EXTRA_AFTER_FLIPS, MAX_K_FINE,
)
from tm1.applications.optimization.parametric_objectives import (
    DEFAULT_SOLID_DENSITY_KG_M3, HEAT_AGGREGATION_MODES, MACRO_VARIABLES, OBJECTIVE_MODES,
    validate_objective_degrees_of_freedom, validate_parametric_requirements,
)
from tm1.applications.optimization.parametric_space import (
    ALL_PARAMETRIC_VARIABLES, PORT_VARIABLES, _SHANGHAI_PORT_RATIOS, build_parametric_space,
)
from tm1.data_types.validator import temp_text_to_kelvin
from tm1.model_configs.model_parameters import (
    air_max_pressure_pa, air_pressure_limit_error_zh, load_preparation_df_parameters,
)
from tm1.postprocess.verification_policy import FINE_DP_METRIC_TOL, FINE_METRIC_TOL, PARAMETRIC_MAX_LOW_RE_HEAT_SHARE

from .colormap_popover import ToggleSwitch
from .inspector_drawer import BandHeader
from .parametric_opt_state import QuickToBoSeed, format_fine_check_tolerance_text
from .quick_design_panel import _SegmentedChoice
from .theme import RADIUS_INPUT, get_theme
from .window_config import config_from_window, fluid_types_from_window, mass_flow_active

_DEFAULT_MATERIAL_ZH = "304 不锈钢"
_COND_FIELDS_AB = (
    ("mass_flow_A_kg_s", "mass_flow_B_kg_s", "流量 [kg/s]"),
    ("T_in_A_K", "T_in_B_K", "入口温度 [K]"),
    ("P_in_A_Pa", "P_in_B_Pa", "入口绝压 [Pa]"),
    ("dP_A_max_Pa", "dP_B_max_Pa", "压降上限 [Pa]"),
)
_COND_REQUIRED_LABELS = (
    ("T_in_A_K", "流体 A 入口温度 [K]"), ("P_in_A_Pa", "流体 A 入口绝压 [Pa]"), ("mass_flow_A_kg_s", "流体 A 质量流量 [kg/s]"),
    ("T_in_B_K", "流体 B 入口温度 [K]"), ("P_in_B_Pa", "流体 B 入口绝压 [Pa]"), ("mass_flow_B_kg_s", "流体 B 质量流量 [kg/s]"),
)
_PHYSICAL_COND_KEYS = frozenset(k for k, _ in _COND_REQUIRED_LABELS)
_COND_KEYS = frozenset({"condition_id", *_PHYSICAL_COND_KEYS, "dP_A_max_Pa", "dP_B_max_Pa", "Q_min_W", "case_signature"})
_GUI_REQ_KEYS = frozenset({"objective_mode", "heat_aggregation", "has_q_min", "solid_density_kg_m3", "material_label", "M_max_kg", "V_max_m3", "conditions"})
_GUI_COND_LIM_KEYS = frozenset({"dP_A_max_Pa", "dP_B_max_Pa", "Q_min_W"})
_SIG_FLUID_KEYS = frozenset({"type", "inlet_mode", "T_in_K", "P_in_Pa", "flow_value"})
_SIG_VEL_KEYS = frozenset({"fluid_A", "fluid_B", "is_3d", "geometry", "grid", "bc_A", "bc_B"})
_PORT_TEMPLATES = ("full_open", "shanghai_staggered", "partial_template")
_ARRANGEMENTS = ("cross", "counter")
_METHODS = ("qlognehvi", "qlognei", "sobol")
_PARAM_LIMITS = {"n_init": (2, 256, 8), "n_iter": (0, 200, 12), "q_batch": (1, 8, 1), "seed": (0, 9999, 7)}
_ALLOWED_DRAFT_KEYS = frozenset({
    "mode", "objective_mode", "heat_aggregation", "solid_density_kg_m3", "material_label",
    "M_max_kg", "V_max_m3", "conditions", "envelope_mode", "port_template", "arrangement",
    "active_variables", "bounds", "method", "parameters", "allow_low_re_corners",
    "allow_df_speed_admission", "allow_calibration_transfer", "fine_check",
    "quick_seed", "quick_seed_banner",
})


def _cell_domain_bounds() -> tuple[tuple[float, float], tuple[float, float]]:
    """Read CFD calibration L_cell and t_wall endpoints from backend model parameters."""
    dom = load_preparation_df_parameters()["domain"]
    return (float(dom["L_nodes_mm"][0]), float(dom["L_nodes_mm"][-1])), (float(dom["t_nodes_mm"][0]), float(dom["t_nodes_mm"][-1]))


def _variable_specs() -> dict[str, tuple[str, str, float, float, float, float, float, int]]:
    (l_lo, l_hi), (t_lo, t_hi) = _cell_domain_bounds()
    return {
        "L_dom_m": ("长度 L", "m", 0.02, 5.0, 0.70, 1.30, 0.05, 3),
        "H_dom_m": ("高度 H", "m", 0.02, 5.0, 0.35, 0.65, 0.05, 3),
        "Lz_m": ("深度 Lz", "m", 0.02, 5.0, 0.35, 0.65, 0.05, 3),
        "L_cell_mm": ("胞元 L", "mm", l_lo, l_hi, min(max(5.0, l_lo), l_hi), l_hi, 0.5, 2),
        "t_wall_mm": ("壁厚 t", "mm", t_lo, t_hi, t_lo, t_hi, 0.05, 2),
        "w_frac": ("端口宽比", "", 0.05, 0.90, 0.18, 0.28, 0.02, 3),
        "in_ctr_frac": ("入口中心", "", 0.05, 0.95, 0.65, 0.85, 0.02, 3),
        "out_ctr_frac": ("出口中心", "", 0.05, 0.95, 0.15, 0.35, 0.02, 3),
    }


def _format_display_num(raw: str) -> str:
    txt = str(raw).strip()
    if not txt:
        return ""
    try:
        val = float(txt)
    except ValueError:
        return txt
    return f"{val:.6g}" if math.isfinite(val) and len(txt) > 9 else txt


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


def _parse_temp_k(text: str, unit: str, label: str) -> tuple[str, float]:
    try:
        dec = temp_text_to_kelvin(str(text), unit)
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise ValueError(f"{label}：请输入有限正数") from exc
    val = float(dec)
    if not dec.is_finite() or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{label}：请输入有限正数")
    return str(dec), val


def _is_finite_num(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def _case_condition_signature(cfg) -> dict[str, Any]:
    """Compute a pure-config snapshot signature for condition_inputs without prepare_case."""
    sides: dict[str, Any] = {}
    has_vel = False
    for side in "AB":
        fl = getattr(cfg, f"fluid_{side}")
        is_mf = fl.mass_flow_kg_s is not None
        has_vel = has_vel or (not is_mf)
        sides[f"fluid_{side}"] = {
            "type": str(fl.type),
            "inlet_mode": "mass_flow" if is_mf else "velocity",
            "T_in_K": float(fl.T_in_K),
            "P_in_Pa": float(fl.P_in_Pa),
            "flow_value": float(fl.mass_flow_kg_s) if is_mf else float(fl.u_mps),
        }
    if not has_vel:
        return sides
    g, sv, fg = cfg.geometry, cfg.solver, cfg.flags
    sig: dict[str, Any] = {
        **sides,
        "is_3d": bool(cfg.is_3d),
        "geometry": [
            str(g.tpms), float(g.L_cell_mm), float(g.t_wall_mm),
            float(g.L_dom_m), float(g.H_dom_m),
            None if g.Lz_m is None else float(g.Lz_m), float(g.delta_levelset),
        ],
        "grid": [
            int(sv.Nx), int(sv.Ny), int(sv.Nz), bool(fg.port_wall_refine),
            None if fg.fixed_port_x_cells is None else [int(x) for x in fg.fixed_port_x_cells],
        ],
    }
    for side in "AB":
        bc = getattr(cfg, f"bc_{side}")
        sig[f"bc_{side}"] = [
            int(bc.dir), float(bc.in_ctr), float(bc.in_w),
            None if bc.in_z_ctr is None else float(bc.in_z_ctr),
            None if bc.in_z_w is None else float(bc.in_z_w),
        ]
    return sig


def _validate_case_signature(sig: Any, row_num: int) -> None:
    if sig is None:
        return
    err = f"参数优化草稿第 {row_num} 行工况的 case_signature 格式无效。"
    if not isinstance(sig, Mapping) or set(sig) not in ({"fluid_A", "fluid_B"}, _SIG_VEL_KEYS):
        raise ValueError(err)
    modes = []
    for side in ("fluid_A", "fluid_B"):
        fl = sig[side]
        if not isinstance(fl, Mapping) or set(fl) != _SIG_FLUID_KEYS:
            raise ValueError(err)
        if not isinstance(fl["type"], str) or fl["inlet_mode"] not in ("mass_flow", "velocity"):
            raise ValueError(err)
        if not all(_is_finite_num(fl[k]) for k in ("T_in_K", "P_in_Pa", "flow_value")):
            raise ValueError(err)
        modes.append(fl["inlet_mode"])
    if set(sig) == {"fluid_A", "fluid_B"}:
        if any(m != "mass_flow" for m in modes):
            raise ValueError(err)
        return
    if type(sig["is_3d"]) is not bool or "velocity" not in modes:
        raise ValueError(err)
    geom, grid = sig["geometry"], sig["grid"]
    if (
        not isinstance(geom, list) or len(geom) != 7 or not isinstance(geom[0], str)
        or not all(_is_finite_num(geom[i]) for i in (1, 2, 3, 4, 6))
        or (geom[5] is not None and not _is_finite_num(geom[5]))
    ):
        raise ValueError(err)
    if (
        not isinstance(grid, list) or len(grid) != 5
        or not all(type(grid[i]) is int for i in (0, 1, 2)) or type(grid[3]) is not bool
        or (grid[4] is not None and (not isinstance(grid[4], list) or any(type(x) is not int for x in grid[4])))
    ):
        raise ValueError(err)
    for side in ("bc_A", "bc_B"):
        bc = sig[side]
        if (
            not isinstance(bc, list) or len(bc) != 5 or type(bc[0]) is not int
            or not _is_finite_num(bc[1]) or not _is_finite_num(bc[2])
            or any(bc[i] is not None and not _is_finite_num(bc[i]) for i in (3, 4))
        ):
            raise ValueError(err)


def validate_parametric_draft(draft: Any) -> None:
    """Validate every persisted parametric draft key and nested structure before widget mutation."""
    if not isinstance(draft, Mapping):
        raise ValueError("参数优化草稿格式无效：须为字典映射。")
    if unknown := set(draft) - _ALLOWED_DRAFT_KEYS:
        raise ValueError(f"参数优化草稿包含不支持的字段：{sorted(unknown)}")
    for key, allowed in (
        ("mode", ("continuous", "parametric")), ("objective_mode", OBJECTIVE_MODES), ("heat_aggregation", HEAT_AGGREGATION_MODES),
        ("envelope_mode", ("fixed", "variable")), ("port_template", _PORT_TEMPLATES), ("arrangement", _ARRANGEMENTS), ("method", _METHODS),
    ):
        if key in draft and draft[key] not in allowed:
            raise ValueError(f"参数优化草稿字段 {key} 取值无效：{draft[key]!r}")
    density = draft.get("solid_density_kg_m3", DEFAULT_SOLID_DENSITY_KG_M3)
    if not _is_finite_num(density) or float(density) <= 0.0:
        raise ValueError("参数优化草稿字段 solid_density_kg_m3 须为有限正数。")
    for k, allow_none in (("material_label", False), ("M_max_kg", True), ("V_max_m3", True)):
        if k in draft and not (isinstance(draft[k], str) or (allow_none and draft[k] is None)):
            raise ValueError(f"参数优化草稿字段 {k} 须为字符串。")
    for k in ("allow_low_re_corners", "allow_df_speed_admission", "allow_calibration_transfer"):
        if k in draft and type(draft[k]) is not bool:
            raise ValueError(f"参数优化草稿字段 {k} 须为布尔值。")
    if "conditions" in draft:
        conds = draft["conditions"]
        if not isinstance(conds, list) or not (1 <= len(conds) <= 4):
            raise ValueError("参数优化草稿字段 conditions 须包含 1 至 4 行工况。")
        for i, row in enumerate(conds):
            if not isinstance(row, Mapping) or (set(row) - _COND_KEYS):
                raise ValueError(f"参数优化草稿第 {i + 1} 行工况格式无效。")
            if "case_signature" in row:
                _validate_case_signature(row["case_signature"], i + 1)
            if any(
                ck != "case_signature" and not (isinstance(cv, str) or _is_finite_num(cv) or (ck == "Q_min_W" and cv is None))
                for ck, cv in row.items()
            ):
                raise ValueError(f"参数优化草稿第 {i + 1} 行工况包含无效数值。")
    if "active_variables" in draft:
        av = draft["active_variables"]
        if not isinstance(av, list) or any(not isinstance(v, str) or v not in ALL_PARAMETRIC_VARIABLES for v in av) or len(set(av)) != len(av):
            raise ValueError("参数优化草稿字段 active_variables 格式无效。")
    if "bounds" in draft:
        bmap = draft["bounds"]
        if not isinstance(bmap, Mapping) or any(k not in ALL_PARAMETRIC_VARIABLES or not isinstance(p, (list, tuple)) or len(p) != 2 or not all(_is_finite_num(x) for x in p) for k, p in bmap.items()):
            raise ValueError("参数优化草稿字段 bounds 格式无效。")
    if "parameters" in draft:
        pmap = draft["parameters"]
        if not isinstance(pmap, Mapping) or any(k not in _PARAM_LIMITS or type(v) is not int or not (_PARAM_LIMITS[k][0] <= v <= _PARAM_LIMITS[k][1]) for k, v in pmap.items()):
            raise ValueError("参数优化草稿字段 parameters 格式无效。")
    if "fine_check" in draft:
        fc = draft["fine_check"]
        if not isinstance(fc, Mapping) or ("enabled" in fc and type(fc["enabled"]) is not bool):
            raise ValueError("参数优化草稿字段 fine_check 格式无效。")
        kf, ex = fc.get("k_fine", DEFAULT_K_FINE), fc.get("max_extra_after_flips", DEFAULT_MAX_EXTRA_AFTER_FLIPS)
        if type(kf) is not int or not (1 <= kf <= MAX_K_FINE) or type(ex) is not int or not (0 <= ex <= MAX_EXTRA_AFTER_FLIPS):
            raise ValueError("参数优化草稿字段 fine_check 参数范围无效。")
    if "quick_seed" in draft:
        qs = draft["quick_seed"]
        if (
            not isinstance(qs, Mapping) or not qs
            or any(k not in ALL_PARAMETRIC_VARIABLES or not _is_finite_num(v) for k, v in qs.items())
        ):
            raise ValueError("参数优化草稿字段 quick_seed 格式无效。")
    if "quick_seed_banner" in draft and not isinstance(draft["quick_seed_banner"], str):
        raise ValueError("参数优化草稿字段 quick_seed_banner 须为字符串。")


class _RawNumberEdit(QLineEdit):
    """Positive-finite numeric line edit that keeps the given text unchanged."""

    def value(self) -> float:
        return float(self.text().strip())

    def setValue(self, val: float) -> None:
        if type(val) is int:
            self.setText(str(val))
            return
        num = float(val)
        self.setText(str(int(num)) if num.is_integer() and abs(num) < (1 << 53) else repr(num))


class _ConditionRowWidget(QFrame):
    """Labeled inline editor for one parametric operating condition and its limits."""

    changed = Signal()
    remove_requested = Signal(object)

    def __init__(self, data: Mapping[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        t = get_theme()
        self._raw_values: dict[str, str] = {}
        self._loading_display = False
        raw_sig = data.get("case_signature")
        self.case_signature: dict[str, Any] | None = deepcopy(dict(raw_sig)) if isinstance(raw_sig, Mapping) else None
        self.setStyleSheet(f"QFrame {{ background: {t['canvas']}; border: 1px solid {t['border']}; border-radius: {RADIUS_INPUT}px; }}")
        qss = f"QLineEdit {{ background: {t['inp_bg']}; color: {t['inp_fg']}; border: 1px solid {t['inp_border']}; border-radius: 4px; padding: 1px 5px; font-size: 11.5px; }} QLineEdit:focus {{ border: 1.5px solid {t['inp_focus']}; }}"
        cap_qss = f"color: {t['sub']}; font-size: 10.5px; border: none; background: transparent;"
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6); lay.setSpacing(4)
        top = QHBoxLayout(); top.setSpacing(6)
        id_lbl = QLabel("工况 ID"); id_lbl.setStyleSheet(cap_qss)
        self.id_edit = QLineEdit(str(data.get("condition_id", "C1")))
        self.id_edit.setFixedHeight(24); self.id_edit.setStyleSheet(qss)
        self.id_edit.textChanged.connect(lambda _text: self.changed.emit())
        self.remove_btn = QPushButton("×")
        self.remove_btn.setFixedSize(22, 22); self.remove_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.remove_btn.setStyleSheet(f"QPushButton {{ background: transparent; color: {t['sub']}; border: none; font-size: 13px; }} QPushButton:hover {{ color: {t['err']}; }} QPushButton:disabled {{ color: {t['tert']}; }}")
        self.remove_btn.clicked.connect(lambda _=False: self.remove_requested.emit(self))
        for w, st in ((id_lbl, 0), (self.id_edit, 1), (self.remove_btn, 0)):
            top.addWidget(w, st)
        lay.addLayout(top)

        grid = QGridLayout()
        grid.setHorizontalSpacing(4); grid.setVerticalSpacing(3); grid.setColumnStretch(1, 1); grid.setColumnStretch(2, 1)
        for c_i, hdr in ((1, "流体 A 侧"), (2, "流体 B 侧")):
            hl = QLabel(hdr); hl.setStyleSheet(f"color: {t['tert']}; font-size: 10.5px; font-weight: 600; border: none; background: transparent;")
            grid.addWidget(hl, 0, c_i)

        self.fields: dict[str, QLineEdit] = {}
        for r_i, (ka, kb, caption) in enumerate(_COND_FIELDS_AB, start=1):
            cl = QLabel(caption); cl.setStyleSheet(cap_qss); grid.addWidget(cl, r_i, 0)
            for c_i, key in ((1, ka), (2, kb)):
                grid.addWidget(self._mk_field(key, "必填" if "dP" in key else "", qss), r_i, c_i)
        q_lbl = QLabel("最小换热量 Q_min [W]"); q_lbl.setStyleSheet(cap_qss); grid.addWidget(q_lbl, 5, 0)
        grid.addWidget(self._mk_field("Q_min_W", "可选（最小质量/体积必填）", qss), 5, 1, 1, 2)
        lay.addLayout(grid)
        for key in self.fields:
            self.set_field_raw(key, "" if data.get(key) is None else str(data[key]).strip())

    def _mk_field(self, key: str, placeholder: str, qss: str) -> QLineEdit:
        le = QLineEdit()
        le.setPlaceholderText(placeholder)
        le.setFixedHeight(24)
        le.setStyleSheet(qss)
        le.textChanged.connect(lambda text, k=key: self._on_field_edited(k, text))
        self.fields[key] = le
        return le

    def _on_field_edited(self, key: str, text: str) -> None:
        if self._loading_display:
            return
        self._raw_values[key] = text.strip()
        self.fields[key].setToolTip(self._raw_values[key])
        if key in _PHYSICAL_COND_KEYS:
            self.case_signature = None
        self.changed.emit()

    def set_field_raw(self, key: str, raw: str) -> None:
        """Store exact underlying string while showing concise display text."""
        clean = str(raw).strip()
        self._raw_values[key] = clean
        disp = _format_display_num(clean)
        self._loading_display = True
        try:
            self.fields[key].setText(disp)
            self.fields[key].setToolTip(f"精确值：{clean}" if clean and disp != clean else clean)
        finally:
            self._loading_display = False

    def to_raw_dict(self, *, include_signature: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {"condition_id": self.id_edit.text().strip(), **{k: self._raw_values.get(k, self.fields[k].text().strip()) for k in self.fields}}
        if include_signature and self.case_signature is not None:
            out["case_signature"] = deepcopy(self.case_signature)
        return out


class ParametricConfigWidget(QWidget):
    """Rule A configuration drawer body for optimization_parametric_v1 studies."""

    changed = Signal()
    notice_emitted = Signal(str, str, str)

    def __init__(self, form, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._form, self._cond_rows = form, []
        self._var_specs = _variable_specs()
        self._quick_seed: dict[str, float] | None = None
        self._quick_seed_banner_text: str = ""
        t = get_theme()
        self._qss = (
            f"QLineEdit, QAbstractSpinBox, QComboBox {{ background: {t['inp_bg']}; color: {t['inp_fg']}; border: 1px solid {t['inp_border']}; border-radius: {RADIUS_INPUT}px; padding: 2px 6px; font-size: 12px; }}"
            f"QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus {{ border: 1.5px solid {t['inp_focus']}; }}"
            "QAbstractSpinBox QLineEdit { border: none; padding: 0px; background: transparent; }"
            "QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { subcontrol-origin: border; width: 0px; height: 0px; border: none; }"
        )
        self._build(t)
        self._seed_initial_row()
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
        cb.setFixedHeight(28); cb.setStyleSheet(self._qss); cb.currentIndexChanged.connect(slot)
        return cb

    def _mk_spin(self, lo: int, hi: int, val: int, slot, height: int = 28) -> QSpinBox:
        sp = QSpinBox()
        sp.setRange(lo, hi); sp.setValue(val); sp.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        sp.setFixedHeight(height); sp.setStyleSheet(self._qss); sp.valueChanged.connect(slot)
        return sp

    def _mk_dspin(self, lo: float, hi: float, val: float, step: float, dec: int, unit: str, slot, height: int = 24) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi); sp.setDecimals(dec); sp.setSingleStep(step); sp.setValue(val)
        if unit:
            sp.setSuffix(f" {unit}")
        sp.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons); sp.setFixedHeight(height); sp.setStyleSheet(self._qss); sp.valueChanged.connect(slot)
        return sp

    def _mk_edit(self, text: str = "", placeholder: str = "", slot=None) -> QLineEdit:
        le = QLineEdit(text)
        le.setPlaceholderText(placeholder); le.setFixedHeight(28); le.setStyleSheet(self._qss)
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

        self.quick_seed_banner = QWidget()
        self.quick_seed_banner.setStyleSheet("background: transparent; border: none;")
        qbw = QVBoxLayout(self.quick_seed_banner)
        qbw.setContentsMargins(16, 8, 16, 4)
        qbw.setSpacing(0)
        qb_card = QFrame()
        qb_card.setStyleSheet(
            f"QFrame {{ background: {t['canvas']}; border: 1px solid {t['border']}; border-radius: {RADIUS_INPUT}px; }}"
        )
        qb_lay = QVBoxLayout(qb_card)
        qb_lay.setContentsMargins(10, 6, 10, 6)
        qb_lay.setSpacing(4)
        self.quick_seed_label = QLabel("")
        self.quick_seed_label.setWordWrap(True)
        self.quick_seed_label.setTextFormat(Qt.TextFormat.PlainText)
        self.quick_seed_label.setMinimumWidth(0)
        self.quick_seed_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        self.quick_seed_label.setStyleSheet(f"color: {t['sub']}; font-size: 11px; background: transparent; border: none;")
        qb_lay.addWidget(self.quick_seed_label)
        self.clear_quick_seed_btn = QPushButton("清除快速设计初值")
        self.clear_quick_seed_btn.setFixedHeight(22)
        self.clear_quick_seed_btn.setMinimumWidth(0)
        self.clear_quick_seed_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_quick_seed_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {t['sub']}; border: 1px solid {t['border']}; "
            f"border-radius: 4px; padding: 0 8px; font-size: 10.5px; }} QPushButton:hover {{ color: {t['fg']}; }}"
        )
        self.clear_quick_seed_btn.clicked.connect(self.clear_quick_seed)
        qb_lay.addWidget(self.clear_quick_seed_btn, 0, Qt.AlignmentFlag.AlignRight)
        qbw.addWidget(qb_card)
        self.quick_seed_banner.hide()
        root.addWidget(self.quick_seed_banner)

        root.addWidget(BandHeader("目标与材料", collapsible=False, tokens=t))
        obj_body, obj_grid = self._grid_box()
        self.objective_mode = _SegmentedChoice((("Pareto 换热-压降", "pareto_q_dp"), ("最小质量", "min_mass"), ("最小体积", "min_volume")))
        self.objective_mode.value_changed.connect(self._sync_and_emit)
        self.heat_agg_label = self._lbl("换热汇总")
        self.heat_aggregation = self._mk_combo((("最弱工况 Q/Q_min", "worst_ratio"), ("多工况均值", "mean_ratio")), self._emit_changed)
        self.solid_density = _RawNumberEdit()
        self.solid_density.setValue(float(DEFAULT_SOLID_DENSITY_KG_M3))
        self.solid_density.setFixedHeight(28); self.solid_density.setStyleSheet(self._qss); self.solid_density.textChanged.connect(self._emit_changed)
        self.material_label = self._mk_edit(_DEFAULT_MATERIAL_ZH, placeholder="例如 304 不锈钢", slot=self._emit_changed)
        self.m_max_edit, self.v_max_edit = self._mk_edit(placeholder="不限", slot=self._emit_changed), self._mk_edit(placeholder="不限", slot=self._emit_changed)
        for r_i, (lw, fw) in enumerate((
            (self._lbl("目标模式"), self.objective_mode), (self.heat_agg_label, self.heat_aggregation),
            (self._lbl("实体密度 [kg/m³]"), self.solid_density), (self._lbl("材料标签"), self.material_label),
            (self._lbl("质量上限 M_max [kg]"), self.m_max_edit), (self._lbl("体积上限 V_max [m³]"), self.v_max_edit),
        )):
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
        self.cond_hint = self._lbl(f"压降上限 dP_A/dP_B 须显式填写；Q_min 须全有或全无（最小质量/体积必填）；空气入口绝压须低于 {air_max_pressure_pa() / 1e6:g} MPa。", muted=True)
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
        self.envelope_mode.value_changed.connect(self._sync_and_emit)
        self.port_template = self._mk_combo((("全开口", "full_open"), ("上海错列", "shanghai_staggered"), ("自定义模板", "partial_template")), self._sync_and_emit)
        self.arrangement = self._mk_combo((("交叉流", "cross"), ("逆流", "counter")), self._emit_changed)
        for r_i, (cap, w) in enumerate((("外形策略", self.envelope_mode), ("端口模板", self.port_template), ("流动布置", self.arrangement))):
            sp_top.addWidget(self._lbl(cap), r_i, 0)
            sp_top.addWidget(w, r_i, 1)
        sp_lay.addLayout(sp_top)

        var_grid = QGridLayout()
        var_grid.setHorizontalSpacing(4)
        var_grid.setVerticalSpacing(4)
        for col_i, hdr in enumerate(("决策变量", "下界", "上界")):
            var_grid.addWidget(self._lbl(hdr, muted=True), 0, col_i)
        self.var_checks: dict[str, QCheckBox] = {}
        self.var_bounds: dict[str, tuple[QDoubleSpinBox, QDoubleSpinBox]] = {}
        for row_i, key in enumerate(ALL_PARAMETRIC_VARIABLES, start=1):
            lbl, unit, l_lo, l_hi, d_lo, d_hi, step, dec = self._var_specs[key]
            chk = QCheckBox(lbl)
            chk.setChecked(key in ("L_cell_mm", "t_wall_mm"))
            chk.setStyleSheet(f"QCheckBox {{ color: {t['fg']}; font-size: 11.5px; }}")
            chk.toggled.connect(self._sync_and_emit)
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
        self.parameters = {k: self._mk_spin(lo, hi, dv, self._sync_counts) for k, (lo, hi, dv) in _PARAM_LIMITS.items()}
        self.max_eval_val = QLabel("—")
        self.max_eval_val.setStyleSheet(f"color: {t['fg']}; font-size: 12px; font-weight: 500;")
        for r_i, (cap, w) in enumerate((("算法", self.method), ("初始候选", self.parameters["n_init"]), ("迭代轮数", self.parameters["n_iter"]), ("每轮候选", self.parameters["q_batch"]), ("随机种子", self.parameters["seed"]), ("最多评估", self.max_eval_val))):
            mg.addWidget(self._lbl(cap), r_i, 0)
            mg.addWidget(w, r_i, 1)
        self.sw_low_re, self.sw_df_speed, self.sw_cal_transfer, self.sw_fine_check = ToggleSwitch(False, tokens=t), ToggleSwitch(False, tokens=t), ToggleSwitch(True, tokens=t), ToggleSwitch(True, tokens=t)
        self.high_re_lock_label = QLabel("已禁用（不可开启）")
        self.high_re_lock_label.setStyleSheet(f"color: {t['warn']}; font-size: 11.5px; font-weight: 600; background: transparent;")
        for r_i, (w, txt, slot) in enumerate(((self.sw_low_re, "低 Re 死角（探索，双侧显示）", self._emit_changed), (self.sw_df_speed, "速度准备窗 (1c-A)", self._emit_changed), (self.sw_cal_transfer, "标定迁移 (1a / 1b-C)", self._emit_changed), (self.high_re_lock_label, "高 Re 主流外推", None), (self.sw_fine_check, "自动细网终验", self._sync_ui)), start=6):
            if slot is not None:
                w.toggled.connect(slot)
            mg.addWidget(self._lbl(txt), r_i, 0)
            mg.addWidget(w, r_i, 1, Qt.AlignmentFlag.AlignRight)
        self.spin_k_fine = self._mk_spin(1, MAX_K_FINE, DEFAULT_K_FINE, self._emit_changed, height=26)
        self.spin_max_extra = self._mk_spin(0, MAX_EXTRA_AFTER_FLIPS, DEFAULT_MAX_EXTRA_AFTER_FLIPS, self._emit_changed, height=26)
        mg.addWidget(self._lbl("代表点 k_fine (1–3)"), 11, 0)
        mg.addWidget(self.spin_k_fine, 11, 1)
        mg.addWidget(self._lbl("翻转补核 (0–2)"), 12, 0)
        mg.addWidget(self.spin_max_extra, 12, 1)
        self.fine_tol_note = self._lbl(f"复核容差：{format_fine_check_tolerance_text(None)}", muted=True)
        mg.addWidget(self.fine_tol_note, 13, 0, 1, 2)
        root.addWidget(m_body)
        root.addStretch(1)

    def _emit_changed(self, *_args) -> None:
        self.changed.emit()

    def _sync_and_emit(self, *_args) -> None:
        self._sync_ui()
        self.changed.emit()

    def _sync_counts(self, *_args) -> None:
        p = self.parameters
        self.max_eval_val.setText(f"{p['n_init'].value() + p['n_iter'].value() * p['q_batch'].value()} 个设计 × {max(1, len(self._cond_rows))} 工况")
        self.changed.emit()

    def _sync_ui(self, *_args) -> None:
        obj = self.objective_mode.current_value()
        self.heat_agg_label.setVisible(obj == "pareto_q_dp")
        self.heat_aggregation.setVisible(obj == "pareto_q_dp")
        cur_m = self.method.currentData()
        opts = (("qLogNEHVI (多目标)", "qlognehvi"), ("Sobol 均匀采样", "sobol")) if obj == "pareto_q_dp" else (("qLogNEI (单目标)", "qlognei"), ("Sobol 均匀采样", "sobol"))
        self.method.blockSignals(True)
        self.method.clear()
        for lbl, key in opts:
            self.method.addItem(lbl, key)
        self.method.setCurrentIndex(idx if (idx := self.method.findData(cur_m)) >= 0 else 0)
        self.method.blockSignals(False)

        allow_macro, pt_kind = self.envelope_mode.current_value() == "variable", str(self.port_template.currentData() or "full_open")
        allow_ports = pt_kind == "partial_template"
        if pt_kind == "shanghai_staggered":
            if (c_idx := self.arrangement.findData("cross")) >= 0 and self.arrangement.currentIndex() != c_idx:
                self.arrangement.blockSignals(True)
                self.arrangement.setCurrentIndex(c_idx)
                self.arrangement.blockSignals(False)
            self.arrangement.setEnabled(False)
            self.arrangement.setToolTip("上海错列端口模板仅支持交叉流布置")
        else:
            self.arrangement.setEnabled(True)
            self.arrangement.setToolTip("")

        for key in ALL_PARAMETRIC_VARIABLES:
            en = (key not in MACRO_VARIABLES or allow_macro) and (key not in PORT_VARIABLES or allow_ports)
            chk = self.var_checks[key]
            chk.setEnabled(en)
            if not en and chk.isChecked():
                chk.blockSignals(True)
                chk.setChecked(False)
                chk.blockSignals(False)
            for sp in self.var_bounds[key]:
                sp.setEnabled(en and chk.isChecked())

        fc_on = self.sw_fine_check.isChecked()
        self.spin_k_fine.setEnabled(fc_on)
        self.spin_max_extra.setEnabled(fc_on)
        n_c = len(self._cond_rows)
        self.cond_header.set_count(n_c)
        self.add_cond_btn.setEnabled(n_c < 4)
        for r in self._cond_rows:
            r.remove_btn.setEnabled(n_c > 1)
        act = self.active_variables()
        note = f"已激活 {len(act)} 维（须 2–8 维）" + (" · 最小体积须勾选至少 1 个外形尺寸变量" if obj == "min_volume" and not (set(act) & set(MACRO_VARIABLES)) else "")
        self.space_summary.setText(note)
        self._sync_counts()

    def _dispose_row(self, row: _ConditionRowWidget) -> None:
        self._cond_rows_layout.removeWidget(row)
        row.setParent(None)
        row.deleteLater()

    def _clear_condition_rows(self) -> None:
        while self._cond_rows:
            self._dispose_row(self._cond_rows.pop())

    def _append_condition_row(self, data: Mapping[str, Any]) -> None:
        row = _ConditionRowWidget(data, self)
        row.changed.connect(self._emit_changed)
        row.remove_requested.connect(self._remove_condition_row)
        self._cond_rows.append(row)
        self._cond_rows_layout.addWidget(row)
        self._sync_ui()

    def _remove_condition_row(self, row: _ConditionRowWidget) -> None:
        if len(self._cond_rows) <= 1 or row not in self._cond_rows:
            return
        self._cond_rows.remove(row)
        self._dispose_row(row)
        self._sync_ui()
        self.changed.emit()

    def _velocity_flows_from_config(self, cfg) -> tuple[float, float]:
        if not cfg.is_3d:
            raise ValueError("速度换算仅适用于三维 (3D) 模式")
        _, _, conv_a, conv_b = study.condition_inputs(cfg, None)[0]
        return float(conv_a), float(conv_b)

    def _seed_form_row(self, cid: str = "C1") -> dict[str, Any]:
        f, unit = self._form, getattr(self._form, "_temp_unit", "K")
        t_strs: dict[str, str] = {}
        for side in "AB":
            raw_t = str(getattr(f, f"le_Tin{side}").text()).strip()
            try:
                dec = temp_text_to_kelvin(raw_t, unit)
                t_strs[side] = str(dec) if dec.is_finite() else raw_t
            except Exception:
                t_strs[side] = raw_t
        return {
            "condition_id": cid, "T_in_A_K": t_strs["A"], "P_in_A_Pa": str(f.le_PinA.text()).strip(),
            "mass_flow_A_kg_s": str(f.le_mass_flowA.text()).strip() if mass_flow_active(f, "A") else "",
            "T_in_B_K": t_strs["B"], "P_in_B_Pa": str(f.le_PinB.text()).strip(),
            "mass_flow_B_kg_s": str(f.le_mass_flowB.text()).strip() if mass_flow_active(f, "B") else "",
            "dP_A_max_Pa": "", "dP_B_max_Pa": "", "Q_min_W": "",
        }

    def _build_current_snapshot_row(self, cid: str = "C1") -> dict[str, Any]:
        f, unit = self._form, getattr(self._form, "_temp_unit", "K")
        t_txt: dict[str, str] = {}
        p_txt: dict[str, str] = {}
        mf_txt: dict[str, str] = {}
        parsed: dict[str, tuple[float, float, float | None]] = {}
        for side in "AB":
            t_txt[side], t_v = _parse_temp_k(str(getattr(f, f"le_Tin{side}").text()), unit, f"流体 {side} 入口温度 [K]")
            p_txt[side] = str(getattr(f, f"le_Pin{side}").text()).strip()
            p_v = float(_parse_pos_float(p_txt[side], f"流体 {side} 入口绝压 [Pa]"))
            mf_v: float | None = None
            if mass_flow_active(f, side):
                mf_txt[side] = str(getattr(f, f"le_mass_flow{side}").text()).strip()
                mf_v = float(_parse_pos_float(mf_txt[side], f"流体 {side} 质量流量 [kg/s]"))
            parsed[side] = (t_v, p_v, mf_v)
        if parsed["A"][2] is not None and parsed["B"][2] is not None:
            fluids = fluid_types_from_window(f)
            study.validate_condition_air_pressures(
                [{"P_in_A_Pa": parsed["A"][1], "P_in_B_Pa": parsed["B"][1]}], fluids["A"], fluids["B"], error_text=air_pressure_limit_error_zh)
            case_sig: dict[str, Any] = {
                f"fluid_{side}": {
                    "type": str(fluids[side]), "inlet_mode": "mass_flow",
                    "T_in_K": parsed[side][0], "P_in_Pa": parsed[side][1], "flow_value": parsed[side][2],
                }
                for side in "AB"
            }
        else:
            zone_err = "入口速度换算需要均匀胞元几何，请先关闭算例页的连续场/分区开关后再点“使用当前”。"
            chk_z = getattr(f, "chk_zones", None)
            if chk_z is not None and chk_z.isChecked():
                raise ValueError(zone_err)
            try:
                cfg = config_from_window(f, strict=True)
            except Exception as exc:
                raise ValueError(f"无法按当前入口速度换算质量流量：{exc}") from exc
            if cfg.zones.enabled:
                raise ValueError(zone_err)
            try:
                conv_a, conv_b = self._velocity_flows_from_config(cfg)
            except Exception as exc:
                raise ValueError(f"无法按当前入口速度换算质量流量：{exc}；请在工况行显式填写质量流量 [kg/s] 或检查算例页入口输入。") from exc
            if parsed["A"][2] is None:
                mf_txt["A"] = format(conv_a, ".17g")
            if parsed["B"][2] is None:
                mf_txt["B"] = format(conv_b, ".17g")
            case_sig = _case_condition_signature(cfg)
        return {
            "condition_id": cid, "T_in_A_K": t_txt["A"], "P_in_A_Pa": p_txt["A"], "mass_flow_A_kg_s": mf_txt["A"],
            "T_in_B_K": t_txt["B"], "P_in_B_Pa": p_txt["B"], "mass_flow_B_kg_s": mf_txt["B"],
            "dP_A_max_Pa": "", "dP_B_max_Pa": "", "Q_min_W": "", "case_signature": case_sig,
        }

    def _seed_initial_row(self) -> None:
        self._clear_condition_rows()
        self._append_condition_row(self._seed_form_row("C1"))

    def use_current_condition(self) -> None:
        """Validate and copy the active Case form once; preserve existing rows on any error."""
        try:
            row_data = self._build_current_snapshot_row("C1")
        except Exception as exc:
            has_vel = not mass_flow_active(self._form, "A") or not mass_flow_active(self._form, "B")
            self.notice_emitted.emit("入口速度换算失败" if has_vel else "无法使用当前工况", str(exc), "warn")
            return
        self._clear_condition_rows()
        self._append_condition_row(row_data)
        self.changed.emit()

    def add_condition_row(self) -> None:
        """Append one editable condition row with blank dP limits up to the 4-condition limit."""
        if len(self._cond_rows) >= 4:
            return
        used, idx = {r.id_edit.text().strip() for r in self._cond_rows}, len(self._cond_rows) + 1
        while f"C{idx}" in used:
            idx += 1
        seed = self._cond_rows[-1].to_raw_dict() if self._cond_rows else self._seed_form_row()
        seed["condition_id"], seed["dP_A_max_Pa"], seed["dP_B_max_Pa"] = f"C{idx}", "", ""
        self._append_condition_row(seed)
        self.changed.emit()

    def import_conditions_json(self) -> None:
        """Import 1 to 4 conditions and optional validated limits from a JSON file."""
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
            ids, raw_req, validated_req = [str(r["condition_id"]) for r in rows], payload.get("parametric_requirements"), None
            if "parametric_requirements" in payload and raw_req is not None:
                if not isinstance(raw_req, Mapping) or not isinstance(raw_req.get("conditions"), Mapping):
                    raise ValueError("性能要求校验失败：parametric_requirements 及其 conditions 须为对象映射")
                if set(raw_req["conditions"]) != set(ids):
                    raise ValueError(f"性能要求校验失败：限值工况 ID 与工况表不匹配（缺失 {sorted(set(ids) - set(raw_req['conditions']))}，多余 {sorted(set(raw_req['conditions']) - set(ids))}）")
                if "solid_density_kg_m3" in raw_req:
                    dens_raw = raw_req["solid_density_kg_m3"]
                    if not _is_finite_num(dens_raw) or float(dens_raw) <= 0.0:
                        raise ValueError("性能要求校验失败：实体密度 [kg/m³] 须为有限正数")
                    cur_dens = float(dens_raw)
                else:
                    cur_dens = _parse_pos_float(self.solid_density.text(), "实体密度 [kg/m³]")
                cand = {"objective_mode": self.objective_mode.current_value(), "heat_aggregation": str(self.heat_aggregation.currentData() or "worst_ratio"), "solid_density_kg_m3": cur_dens, "material_label": self.material_label.text().strip() or _DEFAULT_MATERIAL_ZH, **dict(raw_req)}
                try:
                    validated_req = validate_parametric_requirements(cand, ids)
                except ValueError as exc:
                    raise ValueError(f"性能要求校验失败：{exc}") from exc
                unsupported = [k for k in sorted(raw_req) if k not in _GUI_REQ_KEYS and raw_req[k] is not None]
                for cid in ids:
                    lim = raw_req["conditions"].get(cid)
                    if isinstance(lim, Mapping):
                        unsupported.extend(f"{cid}.{k}" for k in sorted(lim) if k not in _GUI_COND_LIM_KEYS and lim[k] is not None)
                if unsupported:
                    raise ValueError(f"当前界面不支持编辑以下后端字段，已拒绝导入：{', '.join(unsupported)}")
        except (OSError, ValueError, TypeError) as exc:
            self.notice_emitted.emit("工况导入失败", str(exc), "err")
            return

        self._clear_condition_rows()
        req_conds = validated_req["conditions"] if validated_req is not None else {}
        for row in rows:
            lim = req_conds.get(str(row["condition_id"]))
            entry = {k: str(v) for k, v in row.items()}
            entry["Q_min_W"] = "" if not isinstance(lim, Mapping) or lim.get("Q_min_W") is None else str(lim["Q_min_W"])
            for k in ("dP_A_max_Pa", "dP_B_max_Pa"):
                entry[k] = str(lim[k]) if isinstance(lim, Mapping) and k in lim else ""
            self._append_condition_row(entry)
        if validated_req is not None and isinstance(raw_req, Mapping):
            if "objective_mode" in raw_req:
                self.objective_mode.set_value(validated_req["objective_mode"])
            if "heat_aggregation" in raw_req and (idx := self.heat_aggregation.findData(validated_req["heat_aggregation"])) >= 0:
                self.heat_aggregation.setCurrentIndex(idx)
            if "solid_density_kg_m3" in raw_req:
                self.solid_density.setValue(float(validated_req["solid_density_kg_m3"]))
            if "material_label" in raw_req:
                self.material_label.setText(str(validated_req["material_label"]))
            for key, edit in (("M_max_kg", self.m_max_edit), ("V_max_m3", self.v_max_edit)):
                if key in raw_req:
                    edit.setText("" if validated_req.get(key) is None else str(validated_req[key]))
        self.notice_emitted.emit("工况导入成功", f"已导入 {len(rows)} 个参数优化工况" + ("（文件未含限值，请填写压降上限）" if validated_req is None else "与性能限值"), "ok")
        self.changed.emit()

    def clear_quick_seed(self) -> None:
        """Clear stored Quick Design initial candidate seed and hide the banner."""
        self._quick_seed = None
        self._quick_seed_banner_text = ""
        self.quick_seed_label.clear()
        self.quick_seed_banner.hide()
        self.changed.emit()

    def validate_quick_seed_compatibility(self, config, seed: QuickToBoSeed) -> None:
        """Check current port_template against Case grid and Quick arrangement via public backend validators."""
        backend_rows = [
            {
                "condition_id": str(row["condition_id"]),
                **{k: float(row[k]) for k, _ in _COND_REQUIRED_LABELS},
            }
            for row in seed.conditions
        ]
        active = list(seed.active_variables)
        bounds = [list(seed.bounds[v]) for v in active]
        try:
            space = build_parametric_space(
                study.condition_inputs(config, backend_rows),
                variables=active,
                bounds=bounds,
                port_template=self._build_port_template(seed.arrangement),
                arrangement=seed.arrangement,
                objective_mode="pareto_q_dp",
                solid_density_kg_m3=float(seed.solid_density_kg_m3),
                screen_rounded=False,
                screen_air_1d_df=False,
                screen_inlet_re=False,
            )
        except ValueError as exc:
            raise ValueError(f"当前端口模板与算例网格或流动布置不兼容：{exc}") from exc
        chk = space.check_analytic_feasibility([float(seed.initial_candidate[v]) for v in active])
        grid_prefixes = (
            "coarse_grid_invalid:", "discrete_port_mask_empty:", "discrete_port_span_lt2:",
            "port_out_of_face:", "port_below_min_width:", "port_z_out_of_face:", "port_z_below_min_width:",
        )
        bad = [str(r) for r in (chk.get("reasons") or ()) if str(r).startswith(grid_prefixes)]
        if bad:
            raise ValueError(f"当前端口模板与算例网格不兼容：{'; '.join(bad)}")

    def apply_quick_seed(self, seed: QuickToBoSeed) -> None:
        """Validate and apply a Quick Design handoff seed with manual (signature-free) condition rows."""
        if not isinstance(seed, QuickToBoSeed) or not (1 <= len(seed.conditions) <= 4):
            raise ValueError("快速设计初值数据无效")
        if any(row.get("case_signature") is not None for row in seed.conditions):
            raise ValueError("快速设计转入的工况行不得携带算例页快照签名")
        if not _is_finite_num(seed.solid_density_kg_m3) or float(seed.solid_density_kg_m3) <= 0.0:
            raise ValueError("快速设计实体密度无效")
        self.objective_mode.set_value("pareto_q_dp")
        self.envelope_mode.set_value("fixed")
        if (arr_idx := self.arrangement.findData(seed.arrangement)) >= 0:
            self.arrangement.setCurrentIndex(arr_idx)
        self.solid_density.setValue(float(seed.solid_density_kg_m3))
        self._clear_condition_rows()
        for row in seed.conditions:
            clean_row = {k: v for k, v in row.items() if k != "case_signature"}
            self._append_condition_row(clean_row)
        self._sync_ui()
        active_set = set(seed.active_variables)
        for k, chk in self.var_checks.items():
            if chk.isEnabled():
                chk.setChecked(k in active_set)
        for k, (lo_v, hi_v) in seed.bounds.items():
            if k in self.var_bounds:
                self.var_bounds[k][0].setValue(float(lo_v))
                self.var_bounds[k][1].setValue(float(hi_v))
        self._quick_seed = {k: float(v) for k, v in seed.initial_candidate.items()}
        self._quick_seed_banner_text = str(seed.banner_text)
        self.quick_seed_label.setText(self._quick_seed_banner_text)
        self.quick_seed_banner.setVisible(bool(self._quick_seed_banner_text))
        self._sync_ui()
        self.changed.emit()

    def active_variables(self) -> list[str]:
        """Return currently enabled and checked decision variable names."""
        return [k for k in ALL_PARAMETRIC_VARIABLES if self.var_checks[k].isEnabled() and self.var_checks[k].isChecked()]

    def _build_port_template(self, arrangement: str | None = None) -> str | dict[str, Any]:
        kind = str(self.port_template.currentData() or "full_open")
        if kind != "partial_template":
            return kind
        arr = str(arrangement or self.arrangement.currentData() or "cross")
        return {"kind": "partial_template", "side_B": {"dir": 3 if arr == "cross" else 1, **{k: float(v) for k, v in _SHANGHAI_PORT_RATIOS.items()}}}

    def build_study_arguments(self, config) -> dict[str, Any]:
        """Validate all drawer inputs via GUI checks and backend space/requirement validators."""
        if not config.is_3d:
            raise ValueError("参数优化 (3D) 需要在算例页选择三维模式 (3D)")
        if config.zones.enabled:
            raise ValueError("参数优化 (3D) 使用均匀胞元几何，请先关闭连续场/分区开关")
        active, obj_mode = self.active_variables(), self.objective_mode.current_value()
        if not (2 <= len(active) <= 8):
            raise ValueError(f"参数优化须激活 2–8 个决策变量，当前为 {len(active)} 个")
        if obj_mode == "min_volume" and not (set(active) & set(MACRO_VARIABLES)):
            raise ValueError("搜索空间校验失败：最小体积目标须至少激活 1 个外形尺寸变量（长度 L / 高度 H / 深度 Lz）")
        try:
            validate_objective_degrees_of_freedom(obj_mode, active)
        except ValueError as exc:
            raise ValueError(f"搜索空间校验失败：{exc}") from exc

        pt_kind, arr = str(self.port_template.currentData() or "full_open"), str(self.arrangement.currentData() or "cross")
        if pt_kind == "shanghai_staggered" and arr != "cross":
            raise ValueError("端口模板与流动布置冲突：上海错列模板仅支持交叉流，请修改「端口模板」或「流动布置」")
        (l_dom_lo, l_dom_hi), (t_dom_lo, t_dom_hi) = _cell_domain_bounds()
        bounds: list[list[float]] = []
        for var in active:
            lo, hi = float(self.var_bounds[var][0].value()), float(self.var_bounds[var][1].value())
            if lo >= hi:
                raise ValueError(f"搜索空间校验失败：变量 {self._var_specs[var][0]} 的下界 ({lo:g}) 必须小于上界 ({hi:g})")
            if var == "L_cell_mm" and (lo < l_dom_lo or hi > l_dom_hi):
                raise ValueError(f"搜索空间校验失败：胞元 L 范围 [{lo:g}, {hi:g}] 超出当前标定域 [{l_dom_lo:g}, {l_dom_hi:g}] mm")
            if var == "t_wall_mm" and (lo < t_dom_lo or hi > t_dom_hi):
                raise ValueError(f"搜索空间校验失败：壁厚 t 范围 [{lo:g}, {hi:g}] 超出当前标定域 [{t_dom_lo:g}, {t_dom_hi:g}] mm")
            bounds.append([lo, hi])

        cond_rows, req_conds, seen = [], {}, set()
        current_sig = _case_condition_signature(config)
        for idx, row_w in enumerate(self._cond_rows, start=1):
            raw = row_w.to_raw_dict()
            cid = raw["condition_id"]
            if not cid or cid in seen:
                raise ValueError(f"第 {idx} 行工况 ID 必须唯一且非空")
            if row_w.case_signature is not None and row_w.case_signature != current_sig:
                raise ValueError(f"工况 {cid}：公共工况已改，请点“使用当前”更新工况行")
            seen.add(cid)
            cond_rows.append({"condition_id": cid, **{k: _parse_pos_float(raw[k], f"工况 {cid} {lbl}") for k, lbl in _COND_REQUIRED_LABELS}})
            lim: dict[str, Any] = {k: _parse_pos_float(raw[k], f"工况 {cid} 流体 {s} 压降上限 [Pa]") for k, s in (("dP_A_max_Pa", "A"), ("dP_B_max_Pa", "B"))}
            if (q_min := _parse_pos_float(raw["Q_min_W"], f"工况 {cid} 最小换热量 Q_min [W]", allow_empty=True)) is not None:
                lim["Q_min_W"] = q_min
            req_conds[cid] = lim
        study.validate_condition_air_pressures(cond_rows, config.fluid_A.type, config.fluid_B.type, error_text=air_pressure_limit_error_zh)
        solid_dens = _parse_pos_float(self.solid_density.text(), "实体密度 [kg/m³]")
        space: dict[str, Any] = {"variables": active, "bounds": bounds, "port_template": self._build_port_template(), "arrangement": arr}
        if self._quick_seed and all(v in self._quick_seed for v in active):
            seed_vec = [float(self._quick_seed[v]) for v in active]
            if all(lo <= val <= hi for val, (lo, hi) in zip(seed_vec, bounds)):
                space["initial_candidates"] = [seed_vec]
        reqs: dict[str, Any] = {"objective_mode": obj_mode, "heat_aggregation": str(self.heat_aggregation.currentData() or "worst_ratio"), "solid_density_kg_m3": solid_dens, "material_label": self.material_label.text().strip() or _DEFAULT_MATERIAL_ZH, "conditions": req_conds}
        for key, edit, cap in (("M_max_kg", self.m_max_edit, "质量上限 M_max [kg]"), ("V_max_m3", self.v_max_edit, "体积上限 V_max [m³]")):
            if (val := _parse_pos_float(edit.text(), cap, allow_empty=True)) is not None:
                reqs[key] = val
        kf, ex = int(self.spin_k_fine.value()), int(self.spin_max_extra.value())
        fc = {"enabled": bool(self.sw_fine_check.isChecked()), "k_fine": kf, "max_extra_after_flips": ex, "max_fine_checks": kf + ex, "fine_metric_tol": float(FINE_METRIC_TOL), "fine_dp_metric_tol": float(FINE_DP_METRIC_TOL)}
        pol = dict(allow_low_re_corners=bool(self.sw_low_re.isChecked()), max_low_re_heat_share=float(PARAMETRIC_MAX_LOW_RE_HEAT_SHARE), allow_df_speed_admission=bool(self.sw_df_speed.isChecked()), allow_calibration_transfer=bool(self.sw_cal_transfer.isChecked()), allow_nu_re_extrapolation=False)
        try:
            args = study.parametric_study_arguments(config, cond_rows, space, reqs, str(self.method.currentData()), *(self.parameters[k].value() for k in ("n_init", "n_iter", "q_batch", "seed")), fine_check=fc, **pol)
        except ValueError as exc:
            raise ValueError(f"性能要求校验失败：{exc}") from exc
        try:
            build_parametric_space(study.condition_inputs(config, cond_rows), variables=active, bounds=bounds, port_template=space["port_template"], arrangement=arr, objective_mode=obj_mode, solid_density_kg_m3=reqs["solid_density_kg_m3"], material_label=reqs["material_label"], M_max_kg=reqs.get("M_max_kg"), V_max_m3=reqs.get("V_max_m3"), **pol)
        except ValueError as exc:
            raise ValueError(f"搜索空间校验失败：{exc}") from exc
        return args

    def capture_state(self) -> dict[str, Any]:
        """Serialize current parametric drawer draft fields for preset or session storage."""
        try:
            dens_val: Any = _parse_pos_float(self.solid_density.text(), "实体密度 [kg/m³]")
        except ValueError:
            dens_val = self.solid_density.text().strip()
        return {
            "objective_mode": self.objective_mode.current_value(), "heat_aggregation": str(self.heat_aggregation.currentData() or "worst_ratio"),
            "solid_density_kg_m3": dens_val, "material_label": self.material_label.text().strip() or _DEFAULT_MATERIAL_ZH,
            "M_max_kg": self.m_max_edit.text().strip(), "V_max_m3": self.v_max_edit.text().strip(),
            "conditions": [row.to_raw_dict(include_signature=True) for row in self._cond_rows],
            "envelope_mode": self.envelope_mode.current_value(), "port_template": str(self.port_template.currentData() or "full_open"),
            "arrangement": str(self.arrangement.currentData() or "cross"), "active_variables": self.active_variables(),
            "bounds": {k: [float(lo.value()), float(hi.value())] for k, (lo, hi) in self.var_bounds.items()},
            "method": str(self.method.currentData() or "qlognehvi"), "parameters": {k: int(sp.value()) for k, sp in self.parameters.items()},
            "allow_low_re_corners": bool(self.sw_low_re.isChecked()), "allow_df_speed_admission": bool(self.sw_df_speed.isChecked()),
            "allow_calibration_transfer": bool(self.sw_cal_transfer.isChecked()),
            "fine_check": {"enabled": bool(self.sw_fine_check.isChecked()), "k_fine": int(self.spin_k_fine.value()), "max_extra_after_flips": int(self.spin_max_extra.value())},
            **({"quick_seed": deepcopy(self._quick_seed), "quick_seed_banner": self._quick_seed_banner_text} if self._quick_seed else {}),
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Restore parametric drawer draft fields from a validated state mapping."""
        validate_parametric_draft(state)
        self.objective_mode.set_value(str(state.get("objective_mode", "pareto_q_dp")))
        for cb, key, dv in ((self.heat_aggregation, "heat_aggregation", "worst_ratio"), (self.port_template, "port_template", "full_open"), (self.arrangement, "arrangement", "cross")):
            if (idx := cb.findData(state.get(key, dv))) >= 0:
                cb.setCurrentIndex(idx)
        self.solid_density.setValue(float(state.get("solid_density_kg_m3", DEFAULT_SOLID_DENSITY_KG_M3)))
        self.material_label.setText(str(state.get("material_label") or _DEFAULT_MATERIAL_ZH))
        self.m_max_edit.setText(str(state.get("M_max_kg") or ""))
        self.v_max_edit.setText(str(state.get("V_max_m3") or ""))
        if isinstance(state.get("conditions"), list) and state["conditions"]:
            self._clear_condition_rows()
            for row in deepcopy(state["conditions"])[:4]:
                self._append_condition_row(row)
        self.envelope_mode.set_value(str(state.get("envelope_mode", "fixed")))
        self._sync_ui()
        active_set = set(state["active_variables"]) if "active_variables" in state and state["active_variables"] is not None else {"L_cell_mm", "t_wall_mm"}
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
        for sw, key, dv in ((self.sw_low_re, "allow_low_re_corners", False), (self.sw_df_speed, "allow_df_speed_admission", False), (self.sw_cal_transfer, "allow_calibration_transfer", True)):
            sw.setChecked(bool(state.get(key, dv)))
        fc = state.get("fine_check") or {}
        self.sw_fine_check.setChecked(bool(fc.get("enabled", True)))
        self.spin_k_fine.setValue(int(fc.get("k_fine", DEFAULT_K_FINE)))
        self.spin_max_extra.setValue(int(fc.get("max_extra_after_flips", DEFAULT_MAX_EXTRA_AFTER_FLIPS)))
        qs = state.get("quick_seed")
        if isinstance(qs, Mapping) and qs:
            self._quick_seed = {str(k): float(v) for k, v in qs.items()}
            self._quick_seed_banner_text = str(state.get("quick_seed_banner") or "")
            self.quick_seed_label.setText(self._quick_seed_banner_text)
            self.quick_seed_banner.setVisible(bool(self._quick_seed_banner_text))
        else:
            self._quick_seed = None
            self._quick_seed_banner_text = ""
            self.quick_seed_label.clear()
            self.quick_seed_banner.hide()
        self._sync_ui()
