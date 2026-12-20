from __future__ import annotations

from math import ceil, isfinite
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence
from uuid import uuid4

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPolygonF, QTextDocument
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QSizePolicy,
    QStackedWidget, QStyle, QStyledItemDelegate, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from tm1.model_configs.df_domain import TRAIN_L_NODES, TRAIN_T_NODES

from .colormap_popover import ToggleSwitch
from .design_peek import (
    DesignPeekCard, ObjectiveCell, PeekDesignData, QuickVerificationPanel,
    SelectedQuickDesignData, SelectedQuickDesignPanel, SpecRow,
)
from .field_factory import UnitLineEdit
from .icons import icon
from .inspector_drawer import BandHeader
from .readout_strip import ReadoutItem, ReadoutNotice
from .symbols import ENDASH, NB_THIN, SYM, TIMES, val_unit
from .theme import RADIUS_BTN, RADIUS_INPUT, get_theme
from .volume_dp_view import CasePressureLimit, VolumeDpDesign, VolumeDpView

_FIELD_WIDTH_DESKTOP = 168
_FIELD_WIDTH_COMPACT = 150
_ENERGY_COLUMNS = [
    "构型", "算例", "热侧 Q [W]", "冷侧 Q [W]", "能量不平衡 [%]",
    "诊断状态", "诊断原因", "数值收敛", "构型可行", "终验原因",
]
_ENERGY_STATUS_LABELS = {"available": "可用", "insufficient_data": "数据不足", "unavailable": "不可用"}
_QD_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("拓扑", "拓扑", "l"), (f"{SYM['L']} [mm]", "L [mm]", "r"), (f"{SYM['t']} [mm]", "t [mm]", "r"),
    (f"{SYM['W_H']} [mm]", f"W {TIMES} H [mm]", "r"), (f"{SYM['L_x']} [mm]", "Lx [mm]", "r"),
    ("体积 [L]", "体积 [L]", "r"), ("重量 [kg]", "重量 [kg]", "r"),
    ("热侧压损 [%]", "热侧压损 [%]", "r"), ("冷侧压损 [%]", "冷侧压损 [%]", "r"),
    (f"{SYM['Re']} 热", "Re 热", "r"), (f"{SYM['Re']} 冷", "Re 冷", "r"),
    ("验证域", "验证域", "l"), ("标签", "标签", "l"),
)
_TAG_LABELS = {"min-V": "最小体积", "min-wt": "最轻", "min-dP": "最小压损"}

def _flist(text: str) -> list[float]:
    values = [float(v) for v in text.replace("|", ",").split(",") if v.strip()]
    for v in values:
        if not isfinite(v):
            raise ValueError(f"候选尺寸须为有限数: {v}")
    return values

def _enable_tnum(widget: QWidget) -> None:
    font = widget.font()
    font.setFeature(QFont.Tag("tnum"), 1)
    widget.setFont(font)

def _fmt_num(value: Any, fmt: str) -> str:
    if value is None or isinstance(value, bool):
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    return format(num, fmt) if isfinite(num) else "—"

def _format_tag_chip(raw_tag: str) -> str:
    prefix = "已完成候选内 "
    return prefix + _TAG_LABELS.get(raw_tag[len(prefix):], raw_tag[len(prefix):]) if raw_tag.startswith(prefix) else _TAG_LABELS.get(raw_tag, raw_tag)

def _seg_btn_qss(t: Mapping[str, Any], pad_x: int) -> tuple[str, str]:
    on = f"QPushButton {{ background: {t['seg_on']}; color: {t['fg']}; border: 1px solid {t['border']}; border-radius: 5px; padding: 0 {pad_x}px; font-size: 12px; font-weight: 600; }}"
    off = f"QPushButton {{ background: transparent; color: {t['sub']}; border: none; border-radius: 5px; padding: 0 {pad_x}px; font-size: 12px; font-weight: 400; }} QPushButton:hover {{ color: {t['fg']}; }}"
    return on, off

def _checkbox_qss(t: Mapping[str, Any], *, fg: str | None = None, spacing: int = 0) -> str:
    extra = f"color: {fg}; font-size: 12.5px; " if fg else ""
    return (
        f"QCheckBox {{ {extra}spacing: {spacing}px; background: transparent; }}"
        f"QCheckBox::indicator {{ width: 15px; height: 15px; border-radius: 4px; border: 1px solid {t['chk_border']}; background: {t['chk_bg']}; }}"
        f"QCheckBox::indicator:checked {{ background: {t['chk_checked_bg']}; border: 1px solid {t['chk_checked_border']}; }}"
    )

def _box(layout_cls: type[QVBoxLayout] | type[QHBoxLayout], margins: tuple[int, int, int, int] = (0, 0, 0, 0), spacing: int = 0, parent: QWidget | None = None) -> tuple[QWidget, Any]:
    w = QWidget(parent)
    w.setStyleSheet("background: transparent;")
    lay = layout_cls(w)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return w, lay

def _add_seg_buttons(lay: QHBoxLayout, labels: Sequence[str], height: int, on_click, stretch: int = 0) -> list[QPushButton]:
    buttons: list[QPushButton] = []
    for idx, text in enumerate(labels):
        btn = QPushButton(text)
        btn.setFixedHeight(height)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda _c=False, i=idx: on_click(i))
        buttons.append(btn)
        lay.addWidget(btn, stretch)
    return buttons

class RichHeaderView(QHeaderView):
    def __init__(self, cols: tuple[tuple[str, str, str], ...], parent: QWidget | None = None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._cols = cols
        self.setHighlightSections(False)
        self.setDefaultAlignment(Qt.AlignmentFlag.AlignVCenter)
    def _make_doc(self, html: str, align_ch: str) -> QTextDocument:
        theme = get_theme()
        doc = QTextDocument()
        doc.setDocumentMargin(0)
        font = QFont(self.font())
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.DemiBold)
        doc.setDefaultFont(font)
        opt = doc.defaultTextOption()
        opt.setAlignment(Qt.AlignmentFlag.AlignRight if align_ch == "r" else Qt.AlignmentFlag.AlignLeft)
        doc.setDefaultTextOption(opt)
        align = "right" if align_ch == "r" else "left"
        doc.setHtml(f'<div align="{align}" style="color:{theme["sub"]}; font-size:11.5px; font-weight:600; white-space:nowrap;">{html}</div>')
        return doc
    def rich_width_hint(self, idx: int) -> int:
        html, _, align_ch = self._cols[idx]
        return int(ceil(self._make_doc(html, align_ch).idealWidth())) + 18
    def paintSection(self, painter: QPainter, rect: QRect, logicalIndex: int) -> None:
        theme = get_theme()
        painter.save()
        painter.fillRect(rect, QColor(theme["sunken"]))
        painter.setPen(QPen(QColor(theme["border"]), 0.5))
        y = float(rect.bottom()) - 0.25
        painter.drawLine(QPointF(float(rect.left()), y), QPointF(float(rect.right()), y))
        if 0 <= logicalIndex < len(self._cols):
            html, _, align_ch = self._cols[logicalIndex]
            doc = self._make_doc(html, align_ch)
            doc.setTextWidth(max(12.0, float(rect.width() - 16)))
            painter.translate(rect.left() + 8, rect.top() + (rect.height() - doc.size().height()) / 2.0)
            doc.drawContents(painter)
        painter.restore()

class _QdTableDelegate(QStyledItemDelegate):
    def paint(self, painter: QPainter, option, index) -> None:
        theme = get_theme()
        selected, col, rect = bool(option.state & QStyle.StateFlag.State_Selected), index.column(), option.rect
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(rect, QColor(theme["accent_soft" if selected else "canvas"]))
        painter.setPen(QPen(QColor(theme["border"]), 0.5))
        y = float(rect.bottom()) - 0.25
        painter.drawLine(QPointF(float(rect.left()), y), QPointF(float(rect.right()), y))
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        if col == 11:
            is_ok = text == "域内"
            x, cy = float(rect.left() + 8), float(rect.center().y()) + 0.5
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme["ok" if is_ok else "warn"]))
            if is_ok:
                painter.drawEllipse(QPointF(x + 3.25, cy), 3.1, 3.1)
            else:
                painter.drawPolygon(QPolygonF([QPointF(x + 3.5, cy - 3.2), QPointF(x + 6.8, cy + 2.8), QPointF(x + 0.2, cy + 2.8)]))
            font = QFont(option.font)
            font.setWeight(QFont.Weight.Medium)
            painter.setFont(font)
            painter.setPen(QColor(theme["fg" if is_ok else "warn"]))
            painter.drawText(QRect(rect.left() + 20, rect.top(), max(0, rect.width() - 26), rect.height()), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text)
        elif col == 12:
            x = float(rect.left() + 8)
            font = QFont(option.font)
            font.setPixelSize(11)
            font.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Medium)
            painter.setFont(font)
            fm = QFontMetrics(font)
            cy_top = rect.top() + (rect.height() - 20.0) / 2.0
            bg, fg = theme["accent_soft" if selected else "sunken"], theme["accent_fg" if selected else "sub"]
            for raw_tag in (part.strip() for part in text.split(",") if part.strip()):
                label = _format_tag_chip(raw_tag)
                chip_w = float(fm.horizontalAdvance(label) + 12)
                if x + chip_w > rect.right() - 4:
                    break
                chip_rect = QRectF(x, cy_top, chip_w, 20.0)
                painter.setBrush(QColor(bg))
                painter.setPen(QPen(QColor(theme["border"]), 0.5))
                painter.drawRoundedRect(chip_rect, 5.0, 5.0)
                painter.setPen(QColor(fg))
                painter.drawText(chip_rect, int(Qt.AlignmentFlag.AlignCenter), label)
                x += chip_w + 5.0
        else:
            align = Qt.AlignmentFlag.AlignRight if _QD_COLUMNS[col][2] == "r" else Qt.AlignmentFlag.AlignLeft
            font = QFont(option.font)
            font.setFeature(QFont.Tag("tnum"), 1)
            if selected and col == 0:
                font.setWeight(QFont.Weight.Medium)
            painter.setFont(font)
            fg_brush = index.data(Qt.ItemDataRole.ForegroundRole)
            painter.setPen(fg_brush.color() if fg_brush is not None else QColor(theme["fg"]))
            painter.drawText(rect.adjusted(8, 0, -8, 0), int(align | Qt.AlignmentFlag.AlignVCenter), text)
        painter.restore()

class _PillIsland(QFrame):
    current_changed = Signal(int)
    def __init__(self, labels: tuple[str, ...], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._labels, self._current = labels, 0
        self.setObjectName("qdPillIsland")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(3, 3, 3, 3)
        outer.setSpacing(0)
        self._track = QFrame()
        self._track.setObjectName("qdPillTrack")
        tl = QHBoxLayout(self._track)
        tl.setContentsMargins(2, 2, 2, 2)
        tl.setSpacing(2)
        self._buttons = _add_seg_buttons(tl, labels, 26, lambda i: self.set_current_index(i, emit=True))
        outer.addWidget(self._track)
        self.apply_theme()
    def current_index(self) -> int: return self._current
    def set_current_index(self, index: int, *, emit: bool = False) -> None:
        clamped = max(0, min(int(index), len(self._buttons) - 1))
        changed = clamped != self._current
        self._current = clamped
        self.apply_theme()
        if emit and changed:
            self.current_changed.emit(clamped)
    def apply_theme(self) -> None:
        t = get_theme()
        self.setStyleSheet(f"QFrame#qdPillIsland {{ background: {t['popover']}; border: 1px solid {t['border']}; border-radius: {RADIUS_BTN}px; }}")
        self._track.setStyleSheet(f"QFrame#qdPillTrack {{ background: {t['sunken']}; border: none; border-radius: {RADIUS_INPUT}px; }}")
        on_qss, off_qss = _seg_btn_qss(t, 11)
        for idx, btn in enumerate(self._buttons):
            btn.setStyleSheet(on_qss if idx == self._current else off_qss)

class _SegmentedChoice(QFrame):
    value_changed = Signal(str)
    def __init__(self, items: Sequence[tuple[str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._values, self._current = [val for _, val in items], 0
        self.setObjectName("qdSegRow")
        self.setFixedHeight(28)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        self._buttons = _add_seg_buttons(lay, [cap for cap, _ in items], 24, self.set_current_index, stretch=1)
        self._apply_style()
    def current_index(self) -> int: return self._current
    def current_value(self) -> str: return self._values[self._current]
    def set_value(self, value: str) -> None: self.set_current_index(self._values.index(value))
    def set_label(self, index: int, text: str) -> None: self._buttons[index].setText(text)
    def set_current_index(self, index: int) -> None:
        if not 0 <= index < len(self._values):
            raise IndexError(index)
        changed = index != self._current
        self._current = index
        self._apply_style()
        if changed:
            self.value_changed.emit(self._values[self._current])
    def _apply_style(self) -> None:
        t = get_theme()
        self.setStyleSheet(f"QFrame#qdSegRow {{ background: {t['sunken']}; border: none; border-radius: {RADIUS_INPUT}px; }}")
        on_qss, off_qss = _seg_btn_qss(t, 6)
        for idx, btn in enumerate(self._buttons):
            btn.setStyleSheet(on_qss if idx == self._current else off_qss)

class _PlotWithPeek(QWidget):
    def __init__(self, plot: VolumeDpView, peek: DesignPeekCard, parent: QWidget | None = None):
        super().__init__(parent)
        self._plot, self._peek = plot, peek
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(plot, 1)
        peek.setParent(self)
        peek.raise_()
    def position_peek(self) -> None:
        self._peek.adjustSize()
        self._peek.move(4, max(4, self.height() - self._peek.height() - 4))
        self._peek.raise_()
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.position_peek()

def _route_args(params: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    cell, nodes = params.get("cell"), params.get("nodes")
    args = dict(
        cases_file=params["file"], mode=params["mode"], arrangement=params["arrangement"],
        cell=None if cell is None else dict(topology=cell[0], L_cell_mm=cell[1], t_wall_mm=cell[2]),
        nodes=None if nodes is None else dict(topologies=nodes["topo"], L_cell_mm=nodes["l"], t_wall_mm=nodes["t"]),
        refine=params["refine"], rho_s_kg_m3=params["rho_s"], k_s_W_mK=params["k_s"],
        prop_model=params["prop_model"], height_m=params["height"],
        jobs=1 if getattr(sys, "frozen", False) else -1,
        max_span_m=params["max_span_m"], max_length_m=params["max_length_m"], output_dir=str(output_dir),
    )
    df_mode = params.get("df_mode", "cfd_smooth")
    if df_mode != "cfd_smooth":
        args["df_mode"] = df_mode
    return args

class QuickDesignPage(QWidget):
    activity_changed = Signal()
    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self._key = self._params = self.last_result = self._selected_row = self._action_notice = None
        self._verifying = self._drawer_open = self._compact = self._shell_attached = False
        self._verified_entries: dict[int, Any] = {}
        self._feasible_rows: list[Any] = []
        self._feasible_tags: dict[int, list[str]] = {}
        self._status_kind, self._status_short = "idle", "就绪"
        self._rule_a_grids: list[QGridLayout] = []
        self._rule_a_fields: list[QWidget] = []
        link = window.worker_link
        for sig, slot in ((link.job_snapshot, self._job_snapshot), (link.job_event, self._job_event), (link.job_error, self._job_error), (link.action_error, self._action_error)):
            sig.connect(slot)
        self.setWindowTitle("快速设计工具")
        self.setMinimumSize(640, 520)
        self._build_controls()
    def is_idle(self) -> bool: return self._key is None
    def status_badge_spec(self) -> tuple[str, str]: return self._status_kind, self._status_short
    def drawer_tabs(self) -> tuple[tuple[str, QWidget], ...]: return (("输入", self._input_drawer_body), ("所选设计", self._selected_drawer_body))
    def header_widgets(self) -> tuple[QWidget, QWidget, QWidget, QWidget]: return (self._qd_status_badge, self._qd_export_btn, self._qd_cancel_btn, self._qd_run_btn)
    def attach_to_shell(self) -> None:
        self._shell_attached = True
        self._qd_status.hide()
        self._sync_peek_visibility()
    def readout_spec(self) -> tuple[list[ReadoutItem], ReadoutNotice | None]:
        res = self.last_result
        if res is None:
            return [], self._action_notice
        feasible, best, elapsed = res.get("feasible") or [], res.get("best"), res.get("elapsed_s")
        has_v = best is not None and getattr(best, "V", None) is not None and isfinite(best.V)
        weights = [float(d.weight) for d in feasible if getattr(d, "weight", None) is not None and isfinite(d.weight)]
        has_el = isinstance(elapsed, (int, float)) and isfinite(elapsed)
        items = [
            ReadoutItem("可行设计", str(len(feasible))),
            ReadoutItem(f"最小体积 {SYM['V']}", f"{best.V * 1e3:.3f}" if has_v else "—", "L" if has_v else ""),
            ReadoutItem("最轻", f"{min(weights):.3f}" if weights else "—", "kg" if weights else ""),
            ReadoutItem("用时", (f"{elapsed:.0f}" if elapsed >= 10.0 else f"{elapsed:.1f}") if has_el else "—", "s" if has_el else ""),
        ]
        notice = self._action_notice
        if notice is None and res.get("partial"):
            notice = ReadoutNotice("失败中止" if res.get("termination_reason") == "failed" else "已取消", "部分结果，不代表完整搜索最优", kind="warn")
        return items, notice
    def select_view_tab(self, index: int) -> None:
        clamped = max(0, min(int(index), 2))
        self._view_pill.set_current_index(clamped, emit=False)
        self._view_stack.setCurrentIndex(clamped)
        if clamped == 0:
            QTimer.singleShot(0, self, self._balance_table_columns)
        elif clamped == 1:
            self._sync_peek_visibility()
    def on_drawer_visibility_changed(self, opened: bool) -> None:
        self._drawer_open = bool(opened)
        self._sync_peek_visibility()
    def set_compact(self, compact: bool) -> None:
        compact = bool(compact)
        if self._compact == compact:
            return
        self._compact = compact
        width = _FIELD_WIDTH_COMPACT if compact else _FIELD_WIDTH_DESKTOP
        for grid in self._rule_a_grids:
            grid.setColumnMinimumWidth(1, width)
        for widget in self._rule_a_fields:
            widget.setFixedWidth(width)
        self.selected_panel.set_compact(compact)
    def _notify_shell(self) -> None:
        if not self._shell_attached:
            return
        from .builders_sidebar import refresh_header_status, update_result_sidebar_visibility
        refresh_header_status(self._window)
        update_result_sidebar_visibility(self._window)
        if (refresh_nav := getattr(self._window, "_refresh_workbench_navigation", None)) is not None:
            refresh_nav()
    def _set_status(self, full_text: str, *, kind: str, short_text: str) -> None:
        self._qd_status.setText(full_text)
        self._qd_status_badge.setToolTip(full_text)
        self._status_kind, self._status_short = kind, short_text
        if kind in ("err", "warn"):
            self._action_notice = ReadoutNotice(short_text, full_text, kind=kind)
            if self._shell_attached:
                self._window.dialogs.notify(full_text, kind="error" if kind == "err" else "warn")
        else:
            self._action_notice = None
        self._notify_shell()
    def _sync_export_enabled(self) -> None:
        self._qd_export_btn.setEnabled(bool(self.last_result is not None and self.last_result.get("all")))
    @Slot()
    def import_current_case(self):
        from .quick_design_case import ImportConditionDialog, write_imported_condition
        from .window_config import config_from_window
        try:
            config = config_from_window(self._window, strict=True)
            if config.fluid_A.T_in_K == config.fluid_B.T_in_K:
                raise ValueError("两侧入口温度相同，无法确定热侧。")
        except ValueError as exc:
            self._set_status(str(exc), kind="err", short_text="工况导入失败")
            return
        dialog = ImportConditionDialog(config, self)
        if not dialog.exec():
            return
        if dialog.depth is not None:
            config.geometry.Lz_m = float(dialog.depth.text()) / 1000
        source = self.le_qd_file.text()
        def apply(flows):
            if self.le_qd_file.text() != source or not self.is_idle():
                return
            try:
                path = write_imported_condition(self._window.case_files.store.base_dir, config, flows, dialog)
            except OSError as exc:
                self._set_status(str(exc), kind="err", short_text="工况导入失败")
                return
            self.le_qd_file.setText(str(path))
            self._set_status(f"已导入当前算例 · 热侧 {dialog.hot} / 冷侧 {dialog.cold}", kind="ok", short_text="已导入工况")
        if all(f.mass_flow_kg_s is not None for f in (config.fluid_A, config.fluid_B)):
            apply(dict(mass_flow_A_kg_s=config.fluid_A.mass_flow_kg_s, mass_flow_B_kg_s=config.fluid_B.mass_flow_kg_s))
        else:
            self._window._form_query("case.resolve_inlet_flow", dict(config=config.to_dict(), include_mass_flows=True), apply, title="工况导入失败")
    @Slot()
    def verify_designs(self):
        if self._window._close_pending or not self.is_idle() or not self.last_result or self.last_result["partial"]:
            return
        self._clear_verification()
        directory = self._window.case_files.store.base_dir / "quick-design" / ("verify-" + uuid4().hex)
        self._verifying = True
        self._start_job(
            dict(screening_record=self.last_result["record_path"], output_dir=str(directory), verify_3d=self.verification_panel.options()),
            "正在复核快速设计候选…",
        )
    @Slot()
    def _clear_verification(self):
        if self.last_result is None:
            return
        if self.last_result.get("verification_3d"):
            self.last_result["verification_3d"] = None
            self._verified_entries.clear()
            self._set_status("复核设置已更改，请重新复核。", kind="idle", short_text="待核")
        self.verification_panel.set_result(None, None)
    @Slot()
    def load_verified_case(self):
        from .background_tasks import has_active_tasks
        from .quick_design_case import load_verified_condition
        window = self._window
        if window._close_pending or has_active_tasks(window):
            self._set_status("请等待当前任务结束再载入算例。", kind="warn", short_text="任务进行中")
            return
        panel = self.verification_panel
        _, coarse, fine = panel.condition_rows()
        condition = fine or coarse
        if not condition.get("artifacts"):
            return
        try:
            load_verified_condition(
                window, self._feasible_rows[self._selected_row],
                self.last_result["cases"][condition["case"]], condition, panel.verification["policy"],
            )
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            self._set_status(f"无法载入复核算例：{exc}", kind="err", short_text="载入失败")
    @Slot()
    def transfer_to_parametric_bo(self) -> None:
        from .parametric_opt_state import build_quick_to_bo_seed
        from .window_config import fluid_types_from_window
        window = self._window
        if window._close_pending or self._selected_row is None or not self.last_result:
            return
        cases = list(self.last_result.get("case_list") or ())
        if not (0 <= self._selected_row < len(self._feasible_rows)) or not cases:
            return
        opt = getattr(window, "optimization", None)
        if opt is None or not opt.is_idle():
            self._set_status("无法转入参数优化：优化任务运行中，请等待完成后重试。", kind="warn", short_text="优化运行中")
            return
        try:
            fluids = fluid_types_from_window(window)
            seed = build_quick_to_bo_seed(
                self._feasible_rows[self._selected_row], cases, self.last_result.get("params") or {},
                case_fluid_a=fluids["A"], case_fluid_b=fluids["B"],
            )
            opt.seed_from_quick_design(seed)
        except (ValueError, TypeError) as exc:
            self._set_status(f"无法转入参数优化：{exc}", kind="warn", short_text="无法转入")
    @Slot()
    def submit(self):
        if self._window._close_pending:
            return
        if not self.is_idle():
            if self._qd_cancel_btn.isEnabled():
                self._set_status("设计运行中…", kind="run", short_text="运行中")
            return
        try:
            params = self._gather_inputs()
        except (ValueError, TypeError) as error:
            self._set_status(f"输入解析失败: {error}", kind="err", short_text="输入错误")
            return
        if not params["file"]:
            self._set_status("请先选择算例文件", kind="warn", short_text="待选算例")
            return
        args = _route_args(params, self._window.case_files.store.base_dir / "quick-design" / ("search-" + uuid4().hex))
        self._params, self.last_result, self._selected_row = params, None, None
        self._sync_export_enabled()
        self._feasible_rows, self._feasible_tags = [], {}
        self._qd_table.setRowCount(0)
        self._qd_energy_table.setRowCount(0)
        self.volume_dp_view.clear()
        self.peek_card.set_design(None)
        self.selected_panel.set_data(None)
        self.verification_panel.set_result(None, None)
        self.verification_panel.hide()
        self.to_parametric_bo_btn.setEnabled(False)
        execution = "单候选定尺" if params["mode"] == "fixed" else ("单进程串行（桌面包）" if args["jobs"] == 1 else "并行候选")
        self._start_job(args, f"运行中 · {params['mode']} · {params['arrangement']} · {execution} …")
    def _start_job(self, args, message):
        self._key = uuid4().hex
        self._qd_run_btn.setEnabled(False)
        self._qd_cancel_btn.setEnabled(True)
        self.verification_panel.setEnabled(False)
        self._set_status(message, kind="run", short_text="3D 复核中" if self._verifying else "运行中…")
        try:
            self._window.worker_link.submit_job(self._key, "quick_design.search", args, self._window.run_control.cpu_threads)
        except (OSError, ValueError) as error:
            self._show_error(str(error))
            self._release()
            return
        self.activity_changed.emit()
    @Slot()
    def cancel(self):
        if self._key is not None:
            self._window.worker_link.job_action(self._key, "cancel")
            if self._qd_cancel_btn.isEnabled():
                self._qd_cancel_btn.setEnabled(False)
                if not self._window._close_pending:
                    self._set_status("正在取消 · 等待当前候选批次或计算步结束…", kind="warn", short_text="正在取消")
    @Slot(str, object)
    def _job_snapshot(self, key, snapshot):
        if key == self._key: self._job_state(snapshot)
    @Slot(str, object)
    def _job_event(self, key, event):
        if key == self._key and event["type"] == "state": self._job_state(event["data"])
    @Slot(str, object)
    def _job_error(self, key, error):
        if key == self._key:
            if not self._window._close_pending: self._show_error(error["message"])
            self._release()
    @Slot(str, object)
    def _action_error(self, key, error):
        if key == self._key and not self._window._close_pending:
            self._window.dialogs.notify(error["message"], kind="warn", duration_ms=5000)
    def _job_state(self, data):
        state = data["state"]
        if state not in ("completed", "cancelled", "failed", "interrupted"):
            return
        if self._window._close_pending:
            self._release()
            return
        error = data.get("error")
        message = (f"{error['details'].get('type')}: {error['message']}" if error["details"].get("type") else error["message"]) if error is not None else None
        path = data["outputs"].get("record")
        if path is not None:
            try:
                result = self._read_result(path)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                message = f"无法读取快速设计记录: {exc}"
            else:
                if state != "failed" or result["all"]:
                    self._show_result(result)
        if message is not None:
            self._show_error(message)
        elif path is None and state == "cancelled":
            self._qd_cancel_btn.setEnabled(False)
            self._set_status("3D 复核已取消，已保留初筛结果。" if self._verifying else "已取消 · 未读取算例，无已完成候选", kind="warn", short_text="已取消")
        self._release()
    def _read_result(self, path):
        from tm1.applications.design import record
        from tm1.applications.records import read_record
        body = read_record(path)["body"]
        designs = [record.design(row) for row in body["rows"]]
        feasible = [d for d in designs if d.feasible]
        requested_df = body["inputs"]["options"].get("df_mode") or "cfd_smooth"
        effective_modes, stayed_reason = [], ""
        for design in designs:
            basis = getattr(design, "drag_basis", None)
            mode_i = basis.get("effective_df_mode") if isinstance(basis, dict) else "cfd_smooth"
            if mode_i not in effective_modes:
                effective_modes.append(mode_i)
            if isinstance(basis, dict) and basis.get("stayed_smooth") and not stayed_reason:
                stayed_reason = str(basis.get("reason", ""))
        screening_df = effective_modes[0] if len(effective_modes) == 1 else requested_df
        note = "初筛保持光滑" if (requested_df == "experimental" and screening_df == "cfd_smooth") else ""
        cases_list = [record.design_case(row) for row in body["inputs"]["cases"]]
        return {
            "feasible": feasible, "all": designs, "best": min(feasible, key=lambda d: d.V, default=None),
            "params": self._params, "termination_reason": body["termination_reason"],
            "partial": body["partial"], "case_limits": record.case_limits(body),
            "elapsed_s": body["elapsed_s"], "record_path": str(path),
            "cases": {row["case"]: dc for row, dc in zip(body["inputs"]["cases"], cases_list)},
            "case_list": cases_list, "verification_3d": body.get("verification_3d"),
            "screening_df_mode": screening_df, "screening_drag_note": note, "screening_drag_reason": stayed_reason,
        }
    def _release(self):
        self._key = None
        self._verifying = False
        self.verification_panel.setEnabled(True)
        self._qd_cancel_btn.setEnabled(False)
        self._qd_run_btn.setEnabled(True)
        self._sync_export_enabled()
        self.activity_changed.emit()
        self._notify_shell()
    @Slot(object)
    def _show_result(self, result):
        self._qd_cancel_btn.setEnabled(False)
        self.last_result = result
        self._sync_export_enabled()
        feasible, best = result["feasible"], result["best"]
        self.verification_panel.set_screening_drag_mode(result.get("screening_df_mode", "cfd_smooth"), note=result.get("screening_drag_note", ""))
        self.verification_panel.setVisible(bool(feasible) and not result["partial"])
        self._verified_entries.clear()
        verification = result.get("verification_3d")
        if verification:
            from tm1.applications.design.verify_3d import select_top_k_candidates
            shortlist = select_top_k_candidates(result["all"], verification["policy"]["top_k"])
            self._verified_entries = {id(shortlist[item["screening_rank"] - 1]): item for item in verification["candidates"]}
        if feasible:
            from tm1.applications.design.verify_3d import DEFAULT_TOP_K
            count = self.verification_panel.count
            count.blockSignals(True)
            count.setMaximum(len(feasible))
            if not self._verifying:
                count.setValue(min(DEFAULT_TOP_K, len(feasible)))
            count.blockSignals(False)
        self._fill_table(feasible, partial=result["partial"])
        self._fill_energy_table(result["all"])
        self._populate_volume_dp(result)
        if result["partial"]:
            state = "失败中止" if result["termination_reason"] == "failed" else "已取消"
            text = f"{state} · 保留 {len(result['all'])} 个已完成候选，其中 {len(feasible)} 个可行 · 部分结果，不代表完整搜索最优"
            kind, short_text = ("err" if result["termination_reason"] == "failed" else "warn"), f"{state} · 部分结果"
        elif not feasible:
            from tm1.applications.design import sizing
            span, length = result["params"]["max_span_m"] or sizing.S_MAX, result["params"]["max_length_m"] or sizing.LX_MAX
            text, kind, short_text = f"无可行设计 · 宽度上限 {span * 1000:g} mm · 长度上限 {length * 1000:g} mm", "warn", "无可行设计"
        elif verification is not None:
            focus = (verification["recommended"] or {}).get("rank_3d", 1)
            for idx, design in enumerate(self._feasible_rows):
                if self._verified_entries.get(id(design), {}).get("rank_3d") == focus:
                    self._select_feasible_row(idx)
                    break
            text = verification["recommendation_label_zh"] if verification["policy"]["fine_check"] else "待核"
            kind, short_text = ("ok" if verification["recommendation_track"] == "formal" else "warn"), text.split("（")[0]
        else:
            text, kind, short_text = f"完成 · {len(feasible)} 可行 · min-V: {best.topo} l={best.l:g} t={best.t:g} V={best.V * 1e3:.3f}L", "ok", "完成"
        self._set_status(text, kind=kind, short_text=short_text)
    @Slot(str)
    def _show_error(self, message):
        self._qd_cancel_btn.setEnabled(False)
        retained = (
            " · 已保留完整初筛结果" if self._verifying
            else (f" · 保留 {len(self.last_result['all'])} 个已完成候选 · 部分结果，不代表完整搜索最优" if self.last_result is not None else "")
        )
        self._set_status(f"错误: {message}{retained}", kind="err", short_text="运行失败")
    def _gather_inputs(self) -> dict:
        def positive(attr: str, label: str, divisor: float = 1.0) -> float:
            try:
                value = float(getattr(self, attr).text()) / divisor
            except ValueError as exc:
                raise ValueError(f"{label}须为数字") from exc
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{label}必须为有限正数")
            return value
        mode = self.mode_selector.current_value()
        params: dict[str, Any] = {
            "file": self.le_qd_file.text(), "mode": mode, "arrangement": self.arrangement_selector.current_value(),
            "rho_s": positive("le_qd_rho", "密度 ρ_s"), "k_s": positive("le_qd_ks", "导热系数 k_s"),
            "prop_model": self.prop_model_selector.current_value(), "df_mode": self.df_mode_selector.current_value(),
            "height": positive("le_qd_height", "固定迎风高度 H", 1e3) if self.chk_qd_rect.isChecked() else None,
            "max_span_m": positive("le_qd_span", "宽度上限", 1000) if self.le_qd_span.text().strip() else None,
            "max_length_m": positive("le_qd_length", "长度上限", 1000) if self.le_qd_length.text().strip() else None,
            "refine": self.chk_qd_refine.isChecked(),
        }
        if mode == "fixed":
            params["cell"] = (self.combo_qd_cell_topo.currentText(), positive("le_qd_cell_l", "固定胞元尺寸 L"), positive("le_qd_cell_t", "固定壁厚 t"))
        else:
            topos = [name for name, cb in self.topo_checks.items() if cb.isChecked()]
            if not topos:
                raise ValueError("请至少勾选一种拓扑")
            try:
                l_vals = _flist(self.le_qd_l.text())
            except ValueError as exc:
                raise ValueError(f"胞元尺寸 L 列表格式无效: {exc}") from exc
            try:
                t_vals = _flist(self.le_qd_t.text())
            except ValueError as exc:
                raise ValueError(f"壁厚 t 列表格式无效: {exc}") from exc
            params["nodes"] = {"topo": topos, "l": l_vals, "t": t_vals}
        return params
    def _fill_table(self, feasible, *, partial: bool = False):
        from tm1.applications.design.report import warning_text
        from tm1.applications.design.select import pareto_tags
        rows = sorted(feasible, key=lambda d: d.V)
        tags = pareto_tags(feasible)
        if partial:
            tags = {k: [f"已完成候选内 {tag}" for tag in v] for k, v in tags.items()}
        self._feasible_rows, self._feasible_tags = rows, tags
        def _wh_mm(d) -> str:
            w_s = _fmt_num(d.s * 1e3 if d.s is not None else None, ".0f")
            h_s = _fmt_num((d.height or d.s) * 1e3 if (d.height or d.s) is not None else None, ".0f")
            return "—" if "—" in (w_s, h_s) else f"{w_s} {TIMES} {h_s}"
        tbl, theme = self._qd_table, get_theme()
        tbl.blockSignals(True)
        tbl.setRowCount(len(rows))
        for i, d in enumerate(rows):
            vd, notices = d.validity, warning_text(d)
            validity_str = ";".join(filter(None, (vd, "有警告" if notices else ""))) or "域内"
            vals = (
                str(d.topo or "—"), _fmt_num(d.l, "g"), _fmt_num(d.t, "g"), _wh_mm(d),
                _fmt_num(d.Lx * 1e3 if d.Lx is not None else None, ".1f"),
                _fmt_num(d.V * 1e3 if d.V is not None else None, ".3f"), _fmt_num(d.weight, ".3f"),
                _fmt_num(d.dP_hot_max * 100.0 if d.dP_hot_max is not None else None, ".2f"),
                _fmt_num(d.dP_cold_max * 100.0 if d.dP_cold_max is not None else None, ".2f"),
                _fmt_num(d.Re_hot_max, ".0f"), _fmt_num(d.Re_cold_max, ".0f"),
                validity_str, ",".join(tags.get(id(d), [])),
            )
            for j, v in enumerate(vals):
                item = QTableWidgetItem(str(v))
                item.setTextAlignment((Qt.AlignmentFlag.AlignRight if _QD_COLUMNS[j][2] == "r" else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
                if j == 11 and notices:
                    item.setToolTip(notices)
                if vd or notices:
                    item.setForeground(QColor(theme["warn"]))
                tbl.setItem(i, j, item)
            tbl.setRowHeight(i, 36)
        tbl.blockSignals(False)
        if rows:
            self._select_feasible_row(0)
        else:
            self._selected_row = None
            self.peek_card.set_design(None)
            self.selected_panel.set_data(None)
            self.to_parametric_bo_btn.setEnabled(False)
        QTimer.singleShot(0, self, self._balance_table_columns)
    def _populate_volume_dp(self, result: dict[str, Any]) -> None:
        case_limits: list[CasePressureLimit] = []
        limit_by_case: dict[str, tuple[float, float]] = {}
        for entry in result.get("case_limits") or []:
            cid, h_lim, c_lim = str(entry.get("case", "")), entry.get("dPlim_h"), entry.get("dPlim_c")
            if h_lim is not None and c_lim is not None:
                case_limits.append(CasePressureLimit(cid, float(h_lim), float(c_lim)))
                limit_by_case[cid] = (float(h_lim), float(c_lim))
        designs: list[VolumeDpDesign] = []
        for idx, d in enumerate(self._feasible_rows):
            hot_lim = cold_lim = None
            hot_cid = cold_cid = ""
            percase = getattr(d, "percase", None) or []
            if percase and limit_by_case:
                h_key = str(max(percase, key=lambda pc: pc.get("dP_hot_frac", -1.0)).get("case", ""))
                c_key = str(max(percase, key=lambda pc: pc.get("dP_cold_frac", -1.0)).get("case", ""))
                if h_key in limit_by_case:
                    hot_lim, hot_cid = limit_by_case[h_key][0], h_key
                if c_key in limit_by_case:
                    cold_lim, cold_cid = limit_by_case[c_key][1], c_key
            designs.append(VolumeDpDesign(
                index=idx, topo=str(d.topo), l_mm=float(d.l), t_mm=float(d.t), V_m3=float(d.V),
                dP_hot_max=float(d.dP_hot_max), dP_cold_max=float(d.dP_cold_max),
                tags=tuple(self._feasible_tags.get(id(d), ())), feasible=bool(d.feasible),
                hot_limit_frac=hot_lim, cold_limit_frac=cold_lim, hot_case_id=hot_cid, cold_case_id=cold_cid,
            ))
        partial_text = f"{'失败中止' if result.get('termination_reason') == 'failed' else '已取消'} · 部分候选，不代表完整搜索最优" if result.get("partial") else ""
        self.volume_dp_view.set_data(designs, selected_index=self._selected_row, case_limits=case_limits, partial_text=partial_text)
        self._sync_peek_visibility()
    def _select_feasible_row(self, row_idx: int) -> None:
        if not (0 <= row_idx < len(self._feasible_rows)):
            return
        self._selected_row = row_idx
        self._qd_table.blockSignals(True)
        self._qd_table.selectRow(row_idx)
        self._qd_table.blockSignals(False)
        self.volume_dp_view.set_selected_index(row_idx)
        from tm1.applications.design.report import warning_text
        d = self._feasible_rows[row_idx]
        d_tags = tuple(self._feasible_tags.get(id(d), ()))
        vd, notices = d.validity, warning_text(d)
        ok = not (vd or notices)
        validity_text = ";".join(filter(None, (vd, "有警告" if notices else ""))) or "域内"
        self.peek_card.set_design(PeekDesignData(
            index=row_idx, topo=str(d.topo), l_mm=float(d.l), t_mm=float(d.t), V_m3=float(d.V),
            weight_kg=float(d.weight), dP_hot_max=float(d.dP_hot_max), dP_cold_max=float(d.dP_cold_max),
            Re_hot_max=float(d.Re_hot_max), Re_cold_max=float(d.Re_cold_max), tags=d_tags,
            validity_kind="ok" if ok else "warn", validity_text=validity_text,
        ))
        h_val = d.height or d.s
        wh_text = f"{d.s * 1e3:.0f} {TIMES} {h_val * 1e3:.0f}{NB_THIN}mm" if (d.s is not None and h_val is not None and isfinite(d.s) and isfinite(h_val)) else "—"
        case_rows = tuple(
            (
                f"算例 {pc.get('case', '—')}",
                f"Q {val_unit(_fmt_num(pc['Q_W'] / 1e3 if pc.get('Q_W') is not None else None, '.2f'), 'kW')} · "
                f"热/冷压损 {_fmt_num(pc['dP_hot_frac'] * 100.0 if pc.get('dP_hot_frac') is not None else None, '.2f')} / "
                f"{_fmt_num(pc['dP_cold_frac'] * 100.0 if pc.get('dP_cold_frac') is not None else None, '.2f')}{NB_THIN}%",
            )
            for pc in getattr(d, "percase", None) or []
        )
        self.selected_panel.set_data(SelectedQuickDesignData(
            title_html=f"{d.topo} · {SYM['L']} {val_unit(_fmt_num(d.l, 'g'), 'mm')} · {SYM['t']} {val_unit(_fmt_num(d.t, 'g'), 'mm')}",
            tags=d_tags,
            objectives=(
                ObjectiveCell(f"芯体体积 {SYM['V']}", val_unit(_fmt_num(d.V * 1e3, ".3f"), "L")),
                ObjectiveCell("重量", val_unit(_fmt_num(d.weight, ".3f"), "kg")),
            ),
            spec_rows=(
                SpecRow("验证域", validity_text, status_kind="ok" if ok else "warn", tone="fg" if ok else "warn"),
                SpecRow(f"迎风尺寸 {SYM['W_H']}", wh_text),
                SpecRow(f"流向长度 {SYM['L_x']}", val_unit(_fmt_num(d.Lx * 1e3, ".1f"), "mm")),
                SpecRow(f"热侧压损 {SYM['dP_rel']}", val_unit(_fmt_num(d.dP_hot_max * 100.0, ".2f"), "%")),
                SpecRow(f"冷侧压损 {SYM['dP_rel']}", val_unit(_fmt_num(d.dP_cold_max * 100.0, ".2f"), "%")),
                SpecRow(f"{SYM['Re']} 热", _fmt_num(d.Re_hot_max, ".0f")),
                SpecRow(f"{SYM['Re']} 冷", _fmt_num(d.Re_cold_max, ".0f")),
            ),
            case_rows=case_rows,
        ))
        self.verification_panel.title.setText(f"三维复核 · {d.topo} · {d.l:g} / {d.t:g} mm")
        self.verification_panel.set_result((self.last_result or {}).get("verification_3d"), self._verified_entries.get(id(d)))
        self.to_parametric_bo_btn.setEnabled(bool((self.last_result or {}).get("case_list")))
        self._sync_peek_visibility()
    def _sync_peek_visibility(self) -> None:
        show_peek = self._selected_row is not None and not self._drawer_open and bool(self._feasible_rows)
        self.peek_card.setVisible(show_peek)
        self.volume_dp_view.set_bottom_pad(152 if show_peek else 56)
        if show_peek:
            self._plot_host.position_peek()
    def _open_selected_details(self, index: int) -> None:
        self._select_feasible_row(index)
        appearance = getattr(self._window, "appearance", None)
        if appearance is not None and hasattr(appearance, "select_drawer_tab"):
            appearance.select_drawer_tab("qd", 1, open_drawer=True)
    def _fill_energy_table(self, results):
        from tm1.applications.design.report import cid
        rows = []
        for design in results:
            for pc in design.percase:
                numbers = ["—" if pc.get(k) is None else f"{pc.get(k) * s:.6g}" for k, s in (("Q_W", 1), ("Q_cold_W", 1), ("energy_imbalance_rel", 100))]
                raw_st = pc.get("energy_imbalance_status")
                conv_raw = (pc.get("run_status") or {}).get("converged")
                rows.append([
                    cid(design), str(pc["case"]), *numbers,
                    _ENERGY_STATUS_LABELS.get(str(raw_st), str(raw_st)) if raw_st else "—",
                    pc["energy_imbalance_reason"] if "energy_imbalance_reason" in pc else "未提供能量不平衡诊断",
                    "是" if conv_raw is True else ("否" if conv_raw is False else "—"),
                    "是" if design.feasible else "否", "; ".join(pc.get("acceptance_reasons", [])),
                ])
        table = self._qd_energy_table
        table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                item = QTableWidgetItem(value)
                if j in (2, 3, 4):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                item.setToolTip(value)
                table.setItem(i, j, item)
            table.setRowHeight(i, 32)
    def export(self):
        last = self.last_result
        if last is None or not last["all"]:
            self._set_status("无结果可导出", kind="warn", short_text="无结果")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出设计结果", "quick_design_results.xlsx", "Excel (*.xlsx)")
        if not path:
            return
        try:
            if Path(path).resolve() == Path(last["params"]["file"]).resolve():
                raise ValueError("导出文件不能覆盖输入算例文件")
            from tm1.applications.design.report import write_xlsx
            partial, reason = last["partial"], last["termination_reason"]
            n_total, n_feas, n_det = write_xlsx(path, last["all"], partial=partial, termination_reason=reason, verification_3d=last.get("verification_3d"))
            state = "失败中止" if reason == "failed" else "已取消"
            msg = f"{f'已导出部分结果（{state}）' if partial else '已导出'} → {path}  (构型汇总 {n_total}/可行 {n_feas} · 算例明细 {n_det} 行)"
            self._qd_status.setText(msg)
            self._qd_status_badge.setToolTip(msg)
            self._action_notice = None
            if self._shell_attached:
                self._window.dialogs.notify(msg, kind="success")
                self._notify_shell()
        except Exception as exc:
            self._set_status(f"导出失败: {exc}", kind="err", short_text="导出失败")
    def _balance_table_columns(self) -> None:
        tbl, hh = self._qd_table, self._qd_header
        avail = tbl.viewport().width()
        if avail <= 40:
            return
        tbl.resizeColumnsToContents()
        need = [max(tbl.sizeHintForColumn(j) + 12, hh.rich_width_hint(j)) for j in range(len(_QD_COLUMNS))]
        need[12] = max(need[12], 148)
        extra = max(0, avail - sum(need) - 2) // len(need)
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        for j, width in enumerate(need):
            hh.resizeSection(j, width + extra)
        hh.setStretchLastSection(True)
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._balance_table_columns()
    def _make_rule_a_section(self, title: str, rows: list[tuple[Any, QWidget]], *, first: bool = False, actions: tuple[tuple[str, Any], ...] = ()) -> QWidget:
        t = get_theme()
        wrap, vl = _box(QVBoxLayout)
        vl.addWidget(BandHeader(title, first=first, collapsible=False, actions=actions, tokens=t))
        body = QWidget()
        body.setStyleSheet("background: transparent;")
        grid = QGridLayout(body)
        grid.setContentsMargins(16, 10, 16, 12)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(0, 1)
        grid.setColumnMinimumWidth(1, _FIELD_WIDTH_COMPACT if self._compact else _FIELD_WIDTH_DESKTOP)
        self._rule_a_grids.append(grid)
        align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        lbl_qss = f"color: {t['sub']}; font-size: 12.5px; font-weight: 400; background: transparent; border: none;"
        for r_i, (label_or_widget, field_widget) in enumerate(rows):
            if isinstance(label_or_widget, QWidget):
                grid.addWidget(label_or_widget, r_i, 0, align)
            else:
                text = str(label_or_widget)
                lbl = QLabel(text)
                if "<" in text:
                    lbl.setTextFormat(Qt.TextFormat.RichText)
                lbl.setStyleSheet(lbl_qss)
                grid.addWidget(lbl, r_i, 0, align)
            grid.addWidget(field_widget, r_i, 1, align)
        vl.addWidget(body)
        return wrap
    def _style_input(self, edit: QLineEdit) -> None:
        t = get_theme()
        edit.setFixedSize(_FIELD_WIDTH_COMPACT if self._compact else _FIELD_WIDTH_DESKTOP, 28)
        edit.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        edit.setStyleSheet(
            f"QLineEdit {{ background: {t['inp_bg']}; color: {t['inp_fg']}; border: 1px solid {t['inp_border']}; "
            f"border-radius: {RADIUS_INPUT}px; padding: 2px 8px; font-size: 12.5px; }}"
            f"QLineEdit:focus {{ border: 1.5px solid {t['inp_focus']}; }}"
            f"QLineEdit:disabled {{ color: {t['tert']}; background: {t['sunken']}; border-color: {t['border']}; }}"
        )
        self._rule_a_fields.append(edit)
    def _build_controls(self) -> None:
        from tm1.applications.design import sizing
        t = get_theme()
        self.setStyleSheet(f"QuickDesignPage {{ background: {t['canvas']}; border: none; }}")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self._qd_status_badge = QPushButton("就绪", self)
        self._qd_status_badge.setFixedHeight(28)
        self._qd_status_badge.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._qd_status_badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        sec_btn_qss = (
            f"QPushButton {{ background: {t['panel']}; color: {t['fg']}; border: 1px solid {t['border_strong']}; "
            f"border-radius: {RADIUS_BTN}px; padding: 0 12px; font-size: 12.5px; font-weight: 500; }}"
            f"QPushButton:hover {{ background: {t['hover']}; }} QPushButton:disabled {{ color: {t['tert']}; }}"
        )
        prim_btn_qss = (
            f"QPushButton {{ background: {t['primary_bg']}; color: {t['primary_fg']}; border: none; "
            f"border-radius: {RADIUS_BTN}px; padding: 0 14px; font-size: 12.5px; font-weight: 600; }}"
            f"QPushButton:hover {{ background: {t['primary_hover']}; }} QPushButton:disabled {{ background: {t['border']}; color: {t['tert']}; }}"
        )
        def _make_btn(text: str, qss: str, slot, *, enabled: bool = True, icon_spec=None, parent=self, height: int = 30) -> QPushButton:
            btn = QPushButton(text, parent)
            btn.setFixedHeight(height); btn.setEnabled(enabled); btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if icon_spec is not None:
                btn.setIcon(icon(icon_spec[0], icon_spec[1])); btn.setIconSize(QSize(icon_spec[2], icon_spec[2]))
            btn.setStyleSheet(qss); btn.clicked.connect(slot)
            return btn
        self._qd_export_btn = _make_btn("导出 xlsx", sec_btn_qss, self.export, enabled=False, icon_spec=("download", t["sub"], 14))
        self._qd_cancel_btn = _make_btn("取消", sec_btn_qss, self.cancel, enabled=False)
        self._qd_run_btn = _make_btn("运行设计", prim_btn_qss, self.submit, icon_spec=("play", t["primary_fg"], 13))
        pill_row = QHBoxLayout(); pill_row.setContentsMargins(14, 6, 14, 2); pill_row.setSpacing(8)
        self._view_pill = _PillIsland(("可行设计", f"体积{ENDASH}压降", "算例能量诊断"))
        self._view_pill.current_changed.connect(self.select_view_tab)
        pill_row.addWidget(self._view_pill); pill_row.addStretch(1); root.addLayout(pill_row)
        self._view_stack = QStackedWidget(); self._view_stack.setStyleSheet("background: transparent;")
        def _init_table(cols: int, labels: Sequence[str], qss: str) -> QTableWidget:
            tbl = QTableWidget(0, cols)
            tbl.setHorizontalHeaderLabels(labels); tbl.verticalHeader().setVisible(False); tbl.setShowGrid(False)
            tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            _enable_tnum(tbl); tbl.setStyleSheet(qss)
            return tbl
        table_wrap, tw_lay = _box(QVBoxLayout, (10, 4, 10, 0))
        tbl = _init_table(
            len(_QD_COLUMNS), [p for _, p, _ in _QD_COLUMNS],
            f"QTableWidget {{ background: {t['canvas']}; color: {t['fg']}; border: none; font-size: 12.5px; outline: 0; }}"
            "QTableWidget::item { border: none; } QScrollBar:vertical { width: 6px; background: transparent; margin: 2px; }"
            f"QScrollBar::handle:vertical {{ background: {t['border_strong']}; border-radius: 3px; min-height: 36px; }}"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }",
        )
        hh = RichHeaderView(_QD_COLUMNS, tbl)
        hh.setFixedHeight(36)
        self._qd_header = hh
        tbl.setHorizontalHeader(hh)
        tbl.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        tbl.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        tbl.setItemDelegate(_QdTableDelegate(tbl))
        tbl.currentCellChanged.connect(lambda row, _c, _pr, _pc: self._select_feasible_row(row) if row >= 0 else None)
        tbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        tw_lay.addWidget(tbl, 1)
        self._view_stack.addWidget(table_wrap)
        self.volume_dp_view = VolumeDpView(bottom_pad=152, tokens=t)
        self.volume_dp_view.design_picked.connect(self._select_feasible_row)
        self.peek_card = DesignPeekCard(None, shadow=True, tokens=t)
        self.peek_card.hide()
        self.peek_card.details_requested.connect(self._open_selected_details)
        self._plot_host = _PlotWithPeek(self.volume_dp_view, self.peek_card)
        self._view_stack.addWidget(self._plot_host)
        energy_page, energy_layout = _box(QVBoxLayout, (12, 4, 12, 8), 6)
        energy_note = QLabel("已完成候选的逐算例诊断（含不可行构型）；能量诊断不参与当前可行性筛选。")
        energy_note.setWordWrap(True)
        energy_note.setStyleSheet(f"color: {t['sub']}; font-size: 12px; background: transparent; border: none;")
        energy_layout.addWidget(energy_note)
        energy_table = _init_table(
            len(_ENERGY_COLUMNS), _ENERGY_COLUMNS,
            f"QTableWidget {{ background: {t['canvas']}; color: {t['fg']}; border: 1px solid {t['border']}; border-radius: {RADIUS_INPUT}px; font-size: 12px; }}"
            f"QHeaderView::section {{ background: {t['sunken']}; color: {t['sub']}; border: none; border-bottom: 1px solid {t['border']}; padding: 6px 8px; font-size: 11.5px; font-weight: 600; }}"
            f"QTableWidget::item {{ padding: 4px 8px; border-bottom: 1px solid {t['border']}; }}"
            f"QTableWidget::item:selected {{ background: {t['accent_soft']}; color: {t['fg']}; }}",
        )
        for index, width in enumerate((155, 65, 105, 105, 130, 130, 180, 85, 85, 180)):
            energy_table.setColumnWidth(index, width)
        energy_layout.addWidget(energy_table, 1)
        self._view_stack.addWidget(energy_page)
        root.addWidget(self._view_stack, 1)
        self._input_drawer_body, in_lay = _box(QVBoxLayout, parent=self)
        le_file = QLineEdit()
        le_file.setPlaceholderText("选择 .xlsx / .csv 算例文件…")
        le_file.setToolTip(
            "算例单位：温度 K · 绝压 kPa · 质量流量 kg/s · 换热量 kW；压降上限填比例（如 5% 填 0.05）。\n"
            "表头：case, hot_fluid, T_in_h_K, P_in_h_kPa, mdot_h, cold_fluid, T_in_c_K, P_in_c_kPa, mdot_c, dPlim_h, dPlim_c，另需 Q_kW 或 dT_h_K。"
        )
        self._style_input(le_file)
        def _browse() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "选择算例文件", "", "算例 (*.xlsx *.csv);;所有文件 (*)")
            if path:
                le_file.setText(path)
        file_section = self._make_rule_a_section(
            "算例文件", [("文件", le_file)], first=True,
            actions=(("从当前算例导入工况", self.import_current_case), ("浏览…", _browse)),
        )
        import_button = file_section.findChild(BandHeader)._action_buttons[0]
        self.activity_changed.connect(lambda: import_button.setEnabled(self.is_idle()))
        in_lay.addWidget(file_section)
        def _make_seg(items: Sequence[tuple[str, str]], tip: str) -> _SegmentedChoice:
            seg = _SegmentedChoice(items)
            seg.setFixedWidth(_FIELD_WIDTH_DESKTOP)
            seg.setToolTip(tip)
            self._rule_a_fields.append(seg)
            return seg
        def _make_unit_edit(val: str, unit: str, tip: str = "", *, enabled: bool = True, placeholder: str = "") -> UnitLineEdit:
            ed = UnitLineEdit(val, unit=unit)
            if tip: ed.setToolTip(tip)
            if not enabled: ed.setEnabled(False)
            if placeholder: ed.setPlaceholderText(placeholder)
            self._style_input(ed)
            return ed
        seg_mode = _make_seg((("自动搜索", "auto"), ("固定胞元", "fixed")), "自动搜索：枚举拓扑、胞元尺寸和壁厚，再为各候选定尺。\n固定胞元：使用指定的拓扑、胞元尺寸和壁厚，搜索芯体尺寸。")
        seg_arr = _make_seg((("交叉流", "cross"), ("逆流", "counter")), "交叉流：两股流体沿相互垂直的方向流动（默认）。\n逆流：两股流体沿同轴反向流动。")
        seg_prop = _make_seg((("均温", "mean"), ("入口定物性", "const")), "均温物性：先按入口温度求解，再按各股流体进出口平均温度更新物性并求解一次（默认）。\n入口定物性：按入口温度取物性，只求解一次。")
        seg_df = _make_seg((("CFD 光滑壁面", "cfd_smooth"), ("实验标定", "experimental")), "选择初筛与后续 3D 复核共用的阻力口径；更改阻力模型须重新运行初筛。\n实验标定仅对惯性项 cF 乘 3D 标定因子；混配或不支持工况整项研究保持光滑。")
        in_lay.addWidget(self._make_rule_a_section("模式与物性", [("模式", seg_mode), ("排列", seg_arr), ("物性", seg_prop), ("阻力", seg_df)]))
        le_rho = _make_unit_edit(str(sizing.RHO_S).removesuffix(".0"), "kg/m³")
        le_ks = _make_unit_edit(str(sizing.K_STEEL).removesuffix(".0"), "W/(m·K)", "固体热导率: 304SS=16, AlSi10Mg≈150, Cu≈300。")
        chk_rect = QCheckBox()
        chk_rect.setChecked(False)
        chk_rect.setToolTip("默认关 = 方形迎风 s×s。勾选 = 矩形：迎风高 H 固定、宽自由，求 min-V。")
        chk_rect.setStyleSheet(_checkbox_qss(t))
        chk_rect_row, cr_lay = _box(QHBoxLayout, spacing=7)
        cr_lay.addWidget(chk_rect)
        lbl_rect = QLabel(f"固定迎风高度 {SYM['H']}")
        lbl_rect.setTextFormat(Qt.TextFormat.RichText)
        lbl_rect.setStyleSheet(f"color: {t['sub']}; font-size: 12.5px; font-weight: 400; background: transparent;")
        cr_lay.addWidget(lbl_rect)
        cr_lay.addStretch(1)
        le_height = _make_unit_edit("750", "mm", "矩形迎风固定高 H [mm]（仅勾选固定迎风高度时生效）。", enabled=False)
        chk_rect.toggled.connect(le_height.setEnabled)
        self.le_qd_span = _make_unit_edit("", "mm", placeholder=f"{sizing.S_MAX * 1000:g}")
        self.le_qd_length = _make_unit_edit("", "mm", placeholder=f"{sizing.LX_MAX * 1000:g}")
        in_lay.addWidget(self._make_rule_a_section(
            "材料与迎风面",
            [(f"密度 {SYM['rho_s']}", le_rho), (f"导热系数 {SYM['k_s']}", le_ks), ("宽度上限", self.le_qd_span), ("长度上限", self.le_qd_length), (chk_rect_row, le_height)],
        ))
        topo_row, tl = _box(QHBoxLayout, spacing=12)
        topo_row.setFixedWidth(_FIELD_WIDTH_DESKTOP)
        self._rule_a_fields.append(topo_row)
        topo_checks: dict[str, QCheckBox] = {}
        chk_qss = _checkbox_qss(t, fg=t["fg"], spacing=6)
        for name in ("Diamond", "Gyroid"):
            cb = QCheckBox(name)
            cb.setChecked(True)
            cb.setStyleSheet(chk_qss)
            topo_checks[name] = cb
            tl.addWidget(cb)
        tl.addStretch(1)
        l_nodes = [str(v).removesuffix(".0") for v in TRAIN_L_NODES]
        t_nodes = [str(v).removesuffix(".0") for v in TRAIN_T_NODES]
        le_l = _make_unit_edit(", ".join(l_nodes), "mm", f"胞元尺寸 L [mm] 列表，逗号分隔。当前 K/cF 的 CFD 节点为 {'/'.join(l_nodes)}。")
        le_t = _make_unit_edit(", ".join(t_nodes), "mm", f"壁厚 t [mm] 列表，逗号分隔。当前 K/cF 的 CFD 节点为 {'/'.join(t_nodes)}。")
        chk_refine = ToggleSwitch(checked=False, tokens=t)
        chk_refine.setToolTip("对枚举最优件再做连续 (L, t) Nelder-Mead 精修（warm-start），使用串行局部搜索。")
        refine_wrap, rw_lay = _box(QHBoxLayout)
        rw_lay.addWidget(chk_refine)
        rw_lay.addStretch(1)
        auto_group = self._make_rule_a_section(
            "搜索范围", [("拓扑", topo_row), (f"胞元 {SYM['L']}", le_l), (f"壁厚 {SYM['t']}", le_t), (f"连续 {SYM['L']}、{SYM['t']} 精修", refine_wrap)]
        )
        in_lay.addWidget(auto_group)
        combo_cell_topo = QComboBox()
        combo_cell_topo.addItems(["Diamond", "Gyroid"])
        combo_cell_topo.setFixedSize(_FIELD_WIDTH_DESKTOP, 28)
        combo_cell_topo.setStyleSheet(
            f"QComboBox {{ background: {t['inp_bg']}; color: {t['inp_fg']}; border: 1px solid {t['inp_border']}; border-radius: {RADIUS_INPUT}px; padding: 2px 8px; font-size: 12.5px; }}"
        )
        self._rule_a_fields.append(combo_cell_topo)
        le_cell_l = _make_unit_edit("7", "mm", "胞元尺寸 L [mm]")
        le_cell_t = _make_unit_edit("0.5", "mm", "壁厚 t [mm]")
        fixed_group = self._make_rule_a_section("固定胞元", [("拓扑", combo_cell_topo), (f"胞元 {SYM['L']}", le_cell_l), (f"壁厚 {SYM['t']}", le_cell_t)])
        fixed_group.setVisible(False)
        in_lay.addWidget(fixed_group)
        in_lay.addStretch(1)
        seg_mode.value_changed.connect(lambda m: (auto_group.setVisible(m == "auto"), fixed_group.setVisible(m != "auto")))
        self._selected_drawer_body, sel_lay = _box(QVBoxLayout, parent=self)
        self.selected_panel = SelectedQuickDesignPanel(None, tokens=t)
        self.verification_panel = QuickVerificationPanel()
        self.verification_panel.verify.clicked.connect(self.verify_designs)
        self.verification_panel.load.clicked.connect(self.load_verified_case)
        self.verification_panel.options_changed.connect(self._clear_verification)
        self.verification_panel.hide()
        sel_lay.addWidget(self.verification_panel)
        handoff_bar, hb_lay = _box(QHBoxLayout, (16, 8, 16, 4), 6, parent=self._selected_drawer_body)
        bo_btn_qss = (
            f"QPushButton {{ background: {t['panel']}; color: {t['fg']}; border: 1px solid {t['border']}; border-radius: {RADIUS_BTN}px; padding: 0 12px; font-size: 12px; font-weight: 500; }}"
            f"QPushButton:hover {{ background: {t['hover']}; border-color: {t['border_strong']}; }} QPushButton:disabled {{ color: {t['tert']}; border-color: {t['border']}; }}"
        )
        self.to_parametric_bo_btn = _make_btn("转入参数优化", bo_btn_qss, self.transfer_to_parametric_bo, enabled=False, parent=None, height=28)
        self.to_parametric_bo_btn.setMinimumWidth(0)
        hb_lay.addWidget(self.to_parametric_bo_btn, 1)
        sel_lay.addWidget(handoff_bar); sel_lay.addWidget(self.selected_panel); sel_lay.addStretch(1)
        lbl_status = QLabel("就绪"); lbl_status.setWordWrap(True)
        lbl_status.setStyleSheet(f"color: {t['sub']}; font-size: 12px; padding: 4px 14px; background: transparent;")
        root.addWidget(lbl_status)
        self.le_qd_file, self.mode_selector, self.arrangement_selector = le_file, seg_mode, seg_arr
        self.le_qd_rho, self.le_qd_ks, self.prop_model_selector, self.df_mode_selector = le_rho, le_ks, seg_prop, seg_df
        self.chk_qd_rect, self.le_qd_height, self.topo_checks = chk_rect, le_height, topo_checks
        self.le_qd_l, self.le_qd_t, self.chk_qd_refine = le_l, le_t, chk_refine
        self.combo_qd_cell_topo, self.le_qd_cell_l, self.le_qd_cell_t = combo_cell_topo, le_cell_l, le_cell_t
        self._qd_table, self._qd_energy_table, self._qd_status = tbl, energy_table, lbl_status
