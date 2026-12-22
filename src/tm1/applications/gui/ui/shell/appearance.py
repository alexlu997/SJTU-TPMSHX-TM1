from __future__ import annotations

import json
import os
import sys
from typing import Any, Callable, Mapping

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QColorDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from tm1.applications.gui.controllers.user_storage import load_appearance_settings, save_appearance_setting
from tm1.applications.gui.ui.theme.colormap_popover import ToggleSwitch
from tm1.applications.gui.ui.widgets.nav_rail import EXPANDED_RAIL_WIDTH, _Hairline, _box, _clear_layout, _paint_rounded_card
from tm1.applications.gui.ui.theme.theme import (
    flat_row_qss, get_density, get_theme, get_theme_name, seg_styles, set_accent_override, set_density, set_theme,
)

_COMPACT_BREAKPOINT = 1360
_DRAWER_PAGES = ("run", "result", "opt", "qd")

class _SettingsPopover(QFrame):
    def __init__(self, appearance: ShellAppearance, tokens: Mapping[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._appearance, self._tokens = appearance, dict(tokens)
        self.setObjectName("settingsPopover"); self.setFixedWidth(308)
        self.setWindowFlags(Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._layout = _box(QVBoxLayout, self, (6, 6, 6, 6), 1)
        self._build()

    def paintEvent(self, event) -> None:
        _paint_rounded_card(self, self._tokens["popover"], self._tokens["border_strong"], 11.0)

    def closeEvent(self, event) -> None:
        rail = getattr(self._appearance.window, "nav_rail", None)
        if rail is not None and not self._appearance.is_rail_expanded(): rail.set_open_action(None)
        super().closeEvent(event)

    def _add_group(self, title: str) -> None:
        lab = QLabel(title); lab.setContentsMargins(10, 7, 10, 3)
        lab.setStyleSheet(f"color: {self._tokens['tert']}; font-size: 11px; font-weight: 600; background: transparent;")
        self._layout.addWidget(lab)

    def _add_separator(self) -> None:
        wrap = QWidget(); wrap.setStyleSheet("background: transparent;")
        _box(QVBoxLayout, wrap, (4, 4, 4, 4)).addWidget(_Hairline(self._tokens["border"]))
        self._layout.addWidget(wrap)

    def _row_frame(self, label_text: str) -> tuple[QFrame, QHBoxLayout]:
        row = QFrame(); row.setFixedHeight(34); row.setStyleSheet("background: transparent; border: none;")
        hl = _box(QHBoxLayout, row, (10, 0, 8, 0), 8)
        lbl = QLabel(label_text)
        lbl.setStyleSheet(f"color: {self._tokens['fg']}; font-size: 12px; font-weight: 400; background: transparent;")
        hl.addWidget(lbl); hl.addStretch(1); self._layout.addWidget(row)
        return row, hl

    def _add_segment_row(self, label_text: str, options: list[tuple[str, str]], active_key: str, on_select: Callable[[str], None]) -> None:
        shell_qss, on_qss, off_qss = seg_styles(self._tokens)
        _, hl = self._row_frame(label_text)
        seg = QFrame(); seg.setStyleSheet(shell_qss)
        sl = _box(QHBoxLayout, seg, (2, 2, 2, 2), 2)
        for key, text in options:
            btn = QPushButton(text); btn.setFixedHeight(22); btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(on_qss if key == active_key else off_qss)
            btn.clicked.connect(lambda _=False, k=key: self._invoke(lambda: on_select(k)))
            sl.addWidget(btn)
        hl.addWidget(seg)

    def _add_toggle_row(self, label_text: str, checked: bool, on_toggle: Callable[[bool], None]) -> None:
        _, hl = self._row_frame(label_text)
        sw = ToggleSwitch(checked=checked, tokens=self._tokens); sw.toggled.connect(on_toggle); hl.addWidget(sw)

    def _add_action_row(self, label_text: str, callback: Callable[[], None], shortcut: str = "", *, enabled: bool = True) -> None:
        t = self._tokens
        btn = QPushButton(); btn.setFixedHeight(31); btn.setEnabled(enabled)
        btn.setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor)
        btn.setStyleSheet(flat_row_qss(t))
        hl = _box(QHBoxLayout, btn, (10, 0, 10, 0), 8)
        lbl = QLabel(label_text); lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lbl.setStyleSheet(f"color: {t['fg'] if enabled else t['tert']}; font-size: 12px; font-weight: 400; background: transparent;")
        hl.addWidget(lbl); hl.addStretch(1)
        if shortcut:
            kbd = QLabel(shortcut); kbd.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            kbd.setStyleSheet(f"color: {t['tert']}; font-size: 11px; background: {t['sunken']}; border: 1px solid {t['border']}; border-radius: 4px; padding: 1px 5px;")
            hl.addWidget(kbd)
        btn.clicked.connect(lambda _=False: self._invoke(callback)); self._layout.addWidget(btn)

    def _invoke(self, callback: Callable[[], None]) -> None: self.close(); callback()
    def rebuild(self, tokens: Mapping[str, Any]) -> None: self._tokens = dict(tokens); _clear_layout(self._layout); self._build()

    def _build(self) -> None:
        w = self._appearance.window
        self._add_group("外观")
        self._add_segment_row("主题", [("light", "浅色"), ("dark", "深色")], get_theme_name(), self._appearance.toggle_theme)
        self._add_segment_row("温度单位", [("K", "K"), ("C", "°C")], getattr(w, "_temp_unit", "K"), self._set_temp_unit)
        self._add_segment_row("界面密度", [("compact", "紧凑"), ("cozy", "适中"), ("comfortable", "宽松")], get_density(), self._appearance.set_density)
        self._add_separator(); self._add_group("工具")
        self._add_action_row("计算日志…", w.dialogs.show_solve_log, enabled=bool((w.single_run.last_log() or "").strip()))
        self._add_action_row("诊断详情…", w.results.show_diag_dialog, enabled=w.cache.has_any_results())
        if hasattr(w, "_toggle_coord_inspector"): self._add_action_row("坐标探针", w._toggle_coord_inspector, "Ctrl+I")
        self._add_action_row("重置为默认参数", w._reset_defaults, "Ctrl+Shift+R")
        self._add_separator(); self._add_group("帮助")
        self._add_action_row("快捷键列表…", w.dialogs.show_shortcuts, "Ctrl+?")
        self._add_action_row("快速上手", w.dialogs.show_quick_tour)
        self._add_action_row("关于 SJTU-TPMSHX…", w.dialogs.show_about)
        self.adjustSize()

    def _set_temp_unit(self, target: str) -> None:
        if getattr(self._appearance.window, "_temp_unit", "K") != target: self._appearance.window._toggle_temp_unit()

class ShellAppearance:
    def __init__(self, window) -> None:
        self.window = window
        self._initial_reveal_scheduled = self._focused = self._rail_expanded = self._syncing_drawer = False
        self._settings_popover: _SettingsPopover | None = None
        self._active_drawer_page: str | None = None
        self._page_drawer: dict[str, dict[str, Any]] = {k: {"open": k != "qd", "tab": 0} for k in _DRAWER_PAGES}
        if (raw := load_appearance_settings().get("inspector")):
            try:
                if isinstance(parsed := json.loads(raw), dict):
                    for key in _DRAWER_PAGES:
                        if isinstance(entry := parsed.get(key), dict):
                            if isinstance(entry.get("open"), bool): self._page_drawer[key]["open"] = entry["open"]
                            tab = entry.get("tab")
                            if isinstance(tab, int) and not isinstance(tab, bool) and tab >= 0:
                                self._page_drawer[key]["tab"] = min(tab, 2 if key == "run" else 1)
            except (TypeError, ValueError):
                pass

    def is_focused(self) -> bool: return self._focused
    def is_rail_expanded(self) -> bool: return self._rail_expanded
    def schedule_initial_reveal(self) -> None: self._initial_reveal_scheduled = True
    def _page_uses_drawer(self) -> bool: return self._current_drawer_page() is not None
    def is_drawer_open(self, page_key: str | None = None) -> bool: return bool(self._page_drawer.get(page_key or self._current_drawer_page() or "run", {}).get("open", True))
    def drawer_tab_for(self, page_key: str) -> int: return int(self._page_drawer.get(page_key, {}).get("tab", 0))
    def _save_inspector_prefs(self) -> None: save_appearance_setting("inspector", json.dumps(self._page_drawer, sort_keys=True))
    def toggle_rail(self) -> None: self.set_rail_expanded(not self._rail_expanded)

    def _current_drawer_page(self) -> str | None:
        w = self.window
        if getattr(w, "page_stack", None) is not None and w.page_stack.currentWidget() is w.quick_design:
            return "qd"
        tab = w.workbench.active_tab
        return "opt" if tab == "pareto" else ("result" if tab in ("temp", "pres", "vel", "3d") else "run")

    def _save_and_restart(self, key: str, value: str, setter: Callable[[str], None], err_desc: str, ok_msg: str) -> None:
        if not save_appearance_setting(key, value):
            QMessageBox.warning(self.window, "设置未保存", f"无法写入{err_desc}，请检查用户配置目录。"); return
        setter(value); self.offer_restart(ok_msg)

    def pick_accent_color(self) -> None:
        col = QColorDialog.getColor(QColor(get_theme().get("accent", "#0E6275")), self.window, "选择强调色")
        if col.isValid(): self._save_and_restart("accent", col.name(), set_accent_override, "强调色设置", f"强调色已保存为 {col.name()}。")

    def set_density(self, name: str) -> None:
        labels = {"compact": "紧凑", "cozy": "适中", "comfortable": "宽松"}
        if name in labels: self._save_and_restart("density", name, set_density, "界面密度设置", f"界面密度已保存为{labels[name]}。")

    def toggle_theme(self, target: str | None = None) -> None:
        cur = get_theme_name()
        new = target if target in ("light", "dark") else ("light" if cur == "dark" else "dark")
        if new != cur: self._save_and_restart("theme", new, set_theme, "主题设置", "主题已保存为浅色。" if new == "light" else "主题已保存为深色。")

    def offer_restart(self, text: str) -> None:
        msg = QMessageBox(self.window); msg.setWindowTitle("外观设置已保存"); msg.setIcon(QMessageBox.Icon.Information)
        msg.setText(text + "重启软件后完整生效。")
        restart_btn = msg.addButton("立即重启", QMessageBox.ButtonRole.AcceptRole)
        msg.addButton("稍后", QMessageBox.ButtonRole.RejectRole); msg.exec()
        if msg.clickedButton() is restart_btn: self.restart()

    def restart(self) -> None:
        from tm1.applications.gui.ui.panels.background_tasks import has_active_tasks
        if has_active_tasks(self.window):
            QMessageBox.information(self.window, "任务仍在运行", "外观设置已保存。请等待当前任务结束后重启软件。"); return
        try: saved = bool(self.window.case_files.save_session())
        except Exception: saved = False
        if not saved:
            QMessageBox.warning(self.window, "会话未保存", "外观设置已保存，但当前输入保存失败。已取消重启，请先保存当前配置。"); return
        cmd = [sys.executable]
        if not getattr(sys, "frozen", False):
            from tm1.run_control.provenance import SOURCE_ROOT
            cmd.append(str(SOURCE_ROOT / "main.py"))
        cmd.extend(sys.argv[1:])
        try: os.execv(sys.executable, cmd)
        except OSError as exc: QMessageBox.warning(self.window, "重启失败", f"请手动重启软件：{exc}")

    def record_drawer_tab(self, strip_index: int) -> None:
        if self._syncing_drawer or (page := self._current_drawer_page()) is None: return
        clamped = max(0, min(int(strip_index), 2 if page == "run" else 1))
        self._page_drawer[page]["tab"] = clamped
        if page == "run": self.window._param_page = clamped
        self._sync_result_param_subbar(page, clamped); self._save_inspector_prefs()

    def _sync_result_param_subbar(self, page: str | None, strip_index: int) -> None:
        if (subbar := getattr(self.window, "_result_param_subbar", None)) is not None:
            show_sub = page == "result" and strip_index == 1
            subbar.setVisible(show_sub)
            if show_sub and (sync_btns := getattr(self.window, "_sync_result_param_btns", None)) is not None: sync_btns()

    def sync_drawer_visibility(self) -> None:
        w = self.window
        if (drawer := getattr(w, "inspector_drawer", None)) is None: return
        page, btn = self._current_drawer_page(), getattr(w, "btn_toggle_drawer", None)
        if page is None:
            drawer.set_open(False); self._sync_result_param_subbar(None, 0)
            if btn is not None: btn.setVisible(False); btn.setChecked(False)
            return
        state = self._page_drawer[page]
        saved_tab = int(state["tab"])
        if page != self._active_drawer_page:
            self._syncing_drawer = True
            try:
                param_idx = max(0, min(int(getattr(w, "_param_page", 0)), 2))
                entries, limit = {
                    "run": ([("几何", 0), ("边界", 1), ("求解", 2)], 2),
                    "result": ([("结果", 3), ("参数", param_idx)], 1),
                    "opt": ([("搜索配置", 4), ("所选方案", 5)], 1),
                    "qd": ([("输入", 6), ("所选设计", 7)], 1),
                }[page]
                saved_tab = max(0, min(saved_tab, limit))
                if page == "run": w._param_page = saved_tab
                drawer.set_strip_entries(entries, active_strip_index=saved_tab)
                self._active_drawer_page = page
            finally:
                self._syncing_drawer = False
        self._sync_result_param_subbar(page, drawer.strip_index())
        show_drawer = bool(state["open"]) and not self._focused
        drawer.set_open(show_drawer)
        if btn is not None:
            btn.setVisible(not self._focused); btn.setChecked(show_drawer)
            btn.setToolTip("收起检查器  Ctrl+]" if show_drawer else "展开检查器  Ctrl+]")
        if page == "qd" and hasattr(w, "quick_design"): w.quick_design.on_drawer_visibility_changed(show_drawer)

    def select_drawer_tab(self, page_key: str, strip_index: int, *, open_drawer: bool | None = None) -> None:
        if page_key not in self._page_drawer: return
        self._page_drawer[page_key]["tab"] = max(0, min(int(strip_index), 2 if page_key == "run" else 1))
        if open_drawer is not None: self._page_drawer[page_key]["open"] = bool(open_drawer)
        self._save_inspector_prefs()
        if self._current_drawer_page() == page_key:
            self._active_drawer_page = None; self.sync_drawer_visibility()

    def set_drawer_open(self, opened: bool, page_key: str | None = None) -> None:
        self._page_drawer[page_key or self._current_drawer_page() or "run"]["open"] = bool(opened)
        self._save_inspector_prefs(); self.sync_drawer_visibility()
        if (fn := getattr(self.window, "_refresh_workbench_navigation", None)) is not None: fn()

    def toggle_drawer(self) -> None:
        if self._focused:
            self.toggle_focus()
            if not self.is_drawer_open(): self.set_drawer_open(True)
            return
        self.set_drawer_open(not self.is_drawer_open())

    def set_rail_expanded(self, expanded: bool) -> None:
        self._rail_expanded = bool(expanded)
        scrim, overlay, rail = (getattr(self.window, a, None) for a in ("_rail_scrim", "expanded_nav_rail", "nav_rail"))
        if rail is not None: rail.set_open_action("expand" if self._rail_expanded else None)
        if scrim is None or overlay is None: return
        if self._rail_expanded:
            self._sync_overlay_geometry()
            if (fn := getattr(self.window, "_refresh_workbench_navigation", None)) is not None: fn()
            scrim.show(); scrim.raise_(); overlay.show(); overlay.raise_()
        else:
            overlay.hide(); scrim.hide()

    def toggle_focus(self) -> None:
        from tm1.applications.gui.ui.builders.sidebar import update_result_sidebar_visibility
        w = self.window
        focused = not self._focused
        if focused and self._rail_expanded: self.set_rail_expanded(False)
        self._focused = focused; self.sync_drawer_visibility()
        if (btn := getattr(w, "btn_focus_view", None)) is not None:
            btn.setChecked(focused); btn.setText("退出专注" if focused else "专注")
        if (card := getattr(w, "_run_status_card", None)) is not None:
            card.setVisible(not w.single_run.is_idle() or (
                card.state in ("running", "cancelling", "error", "cancelled", "paused")
                and not focused and self._current_drawer_page() in ("run", "result")
            ))
        update_result_sidebar_visibility(w)
        w.dialogs.notify("专注当前画布 · 按 F 退出" if focused else "已恢复工作台布局", kind="info", duration_ms=3000)

    def sync_viewport_layout(self) -> None:
        compact = self.window.width() < _COMPACT_BREAKPOINT
        for name in ("inspector_drawer", "readout_strip", "optimization", "quick_design"):
            if (obj := getattr(self.window, name, None)) is not None and hasattr(obj, "set_compact"):
                obj.set_compact(compact)
        self._sync_overlay_geometry()

    def _sync_overlay_geometry(self) -> None:
        if (central := self.window.centralWidget()) is None: return
        rect = central.rect()
        if (scrim := getattr(self.window, "_rail_scrim", None)) is not None: scrim.setGeometry(rect)
        if (overlay := getattr(self.window, "expanded_nav_rail", None)) is not None: overlay.setGeometry(0, 0, EXPANDED_RAIL_WIDTH, rect.height())

    def show_settings_popover(self, anchor: QWidget | None = None) -> None:
        if self._rail_expanded: self.set_rail_expanded(False)
        rail = getattr(self.window, "nav_rail", None)
        if anchor is None and rail is not None: anchor = rail.action_anchor("more")
        if rail is not None: rail.set_open_action("more")
        pop = self._settings_popover
        if pop is None:
            pop = self._settings_popover = _SettingsPopover(self, get_theme(), parent=self.window)
        else:
            pop.rebuild(get_theme())
        if anchor is not None:
            pos = anchor.mapToGlobal(QPoint(anchor.width() + 8, anchor.height() - pop.height()))
            pos.setY(max(self.window.mapToGlobal(QPoint(0, 8)).y(), pos.y()))
            pop.move(pos)
        pop.show()
