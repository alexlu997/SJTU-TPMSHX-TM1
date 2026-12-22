from __future__ import annotations

from PySide6.QtWidgets import QDialog, QMessageBox, QVBoxLayout, QWidget

from tm1.applications.gui.ui.widgets.nav_rail import _box
from tm1.applications.gui.ui.theme.theme import get_theme
from tm1.applications.gui.ui.theme.ui_constants import TOAST_MS_SHORT

_LABEL_TO_2D_TAB = {"Temperature": "temp", "Velocity |U|": "vel", "Pressure": "pres"}
_2D_TAB_TO_LABEL = {v: k for k, v in _LABEL_TO_2D_TAB.items()}
_PAGE_TITLES = {"run": "算例计算", "result": "计算结果", "opt": "优化设计", "qd": "快速设计"}
_FIELD_TABS = ("temp", "pres", "vel")
_RESULT_TABS = ("temp", "pres", "vel", "3d")

class Workbench:
    def __init__(self, window):
        self.window = window
        self.active_tab, self.result_view = "layout", "2d"
        self.split_tabs = self.detached_volume = self.volume_parent_layout = None
        self.detached_canvases = {}
        self.volume_ready = self.volume_error = self.rendered_slices = False
        self.requested_3d_action = self.requested_3d_result = None
        self.requested_3d_background = self.creating_volume = self.imports_ready = False
        self.import_error = self.import_worker = None
        self.last_hover_time = 0.0

    def is_idle(self): return self.import_worker is None and not self.creating_volume

    def prepare_3d(self, callback):
        from tm1.applications.gui.ui.panels.background_tasks import ViewImports
        from tm1.applications.gui.ui.panels.compute_resources import refresh_resource_availability
        if self.import_error or self.imports_ready:
            callback(); return
        if self.import_worker is None:
            self.import_worker = ViewImports(self)
            self.import_worker.prepared.connect(callback)
            self.import_worker.settled.connect(lambda: refresh_resource_availability(self.window))
            refresh_resource_availability(self.window)
            self.import_worker.start()
        else:
            self.import_worker.prepared.connect(callback)

    def schedule_3d_preinit(self):
        from PySide6.QtCore import QTimer
        w = self.window
        def ready():
            self.create_volume_panel()
            if not w._close_pending and self.import_error:
                w.dialogs.notify(f"三维视图暂不可用：{self.import_error}", kind="warn", duration_ms=5000)
        QTimer.singleShot(500, w, lambda: self.prepare_3d(ready) if (w.canvas_3d is None and not w._close_pending) else None)

    def create_volume_panel(self):
        from tm1.applications.gui.ui.panels.compute_resources import refresh_resource_availability
        w = self.window
        if w._close_pending or self.import_error or w.canvas_3d is not None or self.creating_volume: return
        self.creating_volume = True; refresh_resource_availability(w)
        try:
            from tm1.applications.gui.ui.vis3d.panel import ThreeDVisPanel
            panel = ThreeDVisPanel()
            panel.restore_color_ranges(getattr(w, "_volume_color_ranges", {}).get("results", {}))
        except Exception as exc:
            self.import_error = str(exc)
        else:
            placeholder = w._canvas_3d_placeholder
            w._canvas_cards["3d"].layout().replaceWidget(placeholder, panel)
            placeholder.deleteLater(); w._canvas_3d_placeholder = None; w.canvas_3d = panel
            from tm1.applications.gui.ui.builders.canvas import refresh_field_controls
            panel.field_changed.connect(lambda _k: refresh_field_controls(w))
            w._fit_3d_card_to_viewport()
        finally:
            self.creating_volume = False; refresh_resource_availability(w)

    def close_views(self):
        for dlg in (self.detached_volume, *self.detached_canvases.values()):
            if dlg is not None: dlg.closeEvent = lambda ev: ev.accept(); dlg.close()
        self.detached_volume = None; self.detached_canvases.clear()
        for panel in (self.window.canvas_3d, self.window.optimization.volume_panel):
            if panel is not None: panel.cleanup()

    def _sync_shell_header(self, page_key: str) -> None:
        w = self.window
        if (title := getattr(w, "_page_title", None)) is not None: title.setText(_PAGE_TITLES.get(page_key, "算例计算"))
        if hasattr(w, "btn_update_geometry"): w.btn_update_geometry.setVisible(page_key == "run")
        if hasattr(w, "btn_compute"): w.btn_compute.setVisible(page_key == "run" or not w.single_run.is_idle())
        if hasattr(w, "btn_export"): w.btn_export.setVisible(page_key in ("result", "opt"))
        if hasattr(w, "btn_run_info"): w.btn_run_info.setVisible(page_key in ("run", "result"))
        w.appearance.sync_drawer_visibility()
        from tm1.applications.gui.ui.builders.sidebar import refresh_header_status, update_result_sidebar_visibility
        refresh_header_status(w); update_result_sidebar_visibility(w)

    def show_quick_design(self):
        w = self.window
        if not self.requested_3d_background: self.requested_3d_result = self.requested_3d_action = None
        w.page_stack.setCurrentWidget(w.quick_design)
        self._sync_shell_header("qd")
        if (fn := getattr(w, "_refresh_workbench_navigation", None)) is not None: fn()

    def canvas_tab_availability(self):
        w = self.window
        mode = w.results.summary().get("mode")
        is_3d = mode == "3d" if mode is not None else (hasattr(w, "combo_dim") and w.combo_dim.currentIndex() == 1)
        has_2d = self.rendered_slices if is_3d else w.cache.has_results("2d")
        has_3d = is_3d and w.cache.has_results("3d") and not self.volume_error
        return {"layout": True, "temp": has_2d, "pres": has_2d, "vel": has_2d, "3d": has_3d, "pareto": True, "2d_view": has_2d, "result": has_2d or has_3d}

    def update_tab_visibility(self):
        w = self.window
        if not hasattr(w, "_canvas_cards"): return
        rules = self.canvas_tab_availability()
        for nav_key, rule_key in (("run", "layout"), ("result", "result"), ("opt", "pareto")):
            enabled = bool(rules[rule_key])
            w.nav_rail.set_page_enabled(nav_key, enabled)
            if hasattr(w, "expanded_nav_rail"): w.expanded_nav_rail.set_page_enabled(nav_key, enabled)
        if hasattr(w, "btn_view_result"): w.btn_view_result.setEnabled(bool(rules["result"]))
        for key in _RESULT_TABS:
            if (card := w._canvas_cards.get(key)) is not None and not rules[key]: card.hide()
        if (combo := getattr(w, "combo_2d_field", None)) is not None: combo.setEnabled(rules.get("2d_view", False))
        if (seg := getattr(w, "_2d_field_seg", None)) is not None: seg.setEnabled(bool(rules.get("2d_view", False) or rules.get("3d", False)))
        if (rv := getattr(w, "_result_view_btns", None)):
            rv["2d"].setEnabled(rules.get("2d_view", False)); rv["3d"].setEnabled(rules.get("3d", False))
            if rules.get("3d") and not rules.get("2d_view"): self.result_view = "3d"
            elif rules.get("2d_view") and not rules.get("3d"): self.result_view = "2d"
            if (paint := getattr(w, "_paint_result_seg", None)) is not None: paint()
        if not rules.get(self.active_tab, True):
            if w.page_stack.currentWidget() is w.quick_design: self.active_tab = "layout"
            else: self.switch_tab("layout")
        if (fn := getattr(w, "_refresh_workbench_navigation", None)) is not None: fn()
        if hasattr(w, "result_export"): w.result_export.refresh_export_button()

    def split_with_current(self, tab):
        w = self.window
        if w.page_stack.currentWidget() is w.quick_design: self.switch_tab(tab); return
        if tab == "result": tab = "3d" if self.result_view == "3d" else self.resolve_2d_view_card()
        if tab == "2d_view": tab = self.resolve_2d_view_card()
        cur = self.resolve_2d_view_card() if self.active_tab == "2d_view" else self.active_tab
        if cur is None or cur == tab: return
        avail = self.canvas_tab_availability()
        if not (avail.get(cur, False) and avail.get(tab, False)):
            w.dialogs.notify("并排对比需要两个视图均已就绪。", kind="warn", duration_ms=4000); return
        if tab == "3d" and not self.volume_ready: self.request_3d_view(lambda: self.split_with_current(tab)); return
        from tm1.applications.gui.ui.plotting.plot_2d_results import ensure_result_plot
        for key in (cur, tab):
            if key in _FIELD_TABS and not ensure_result_plot(w, key): return
        from tm1.applications.gui.ui.builders.canvas import _layout_split_cards
        _layout_split_cards(w, [cur, tab]); self.active_tab = cur
        w.dialogs.notify(f"并排视图：{cur} ↔ {tab}。单击任意页面恢复单视图。", kind="info", duration_ms=5000)

    def resolve_2d_view_card(self) -> str:
        combo = getattr(self.window, "combo_2d_field", None)
        return _LABEL_TO_2D_TAB.get(combo.currentText() if combo is not None else "Temperature", "temp")

    def toggle_result_view(self):
        w = self.window
        if w.page_stack.currentWidget() is w.quick_design or self.active_tab not in _RESULT_TABS:
            if w.btn_tab_result.isEnabled(): self.switch_tab("result")
            return
        other = "3d" if self.result_view == "2d" else "2d"
        if w._result_view_btns[other].isEnabled():
            self.result_view = other; self.switch_tab("result")

    def request_3d_view(self, on_ready=None, *, background=False):
        from time import perf_counter
        w = self.window
        if (result := w.cache.get_result("3d")) is None: return
        self.requested_3d_action = on_ready or (lambda: self.switch_tab("3d"))
        self.requested_3d_background = background
        if self.requested_3d_result is result: return
        self.requested_3d_result, started = result, perf_counter()

        def ready():
            if self.requested_3d_result is not result: return
            self.requested_3d_result = None
            action, self.requested_3d_action = self.requested_3d_action, None
            if w._close_pending or w.cache.get_result("3d") is not result: return
            from tm1.applications.gui.ui.plotting.plot_3d_results import finalize_plots_3d
            load_err = None
            try: self.volume_ready = bool(finalize_plots_3d(w))
            except Exception as exc: self.volume_ready, load_err = False, exc
            self.volume_error = not self.volume_ready
            result.metadata.setdefault("timings_s", {})["volume_display"] = perf_counter() - started
            if self.volume_ready: w.canvas_3d.show(); w.cache.mark_drawn("3d"); action()
            elif load_err is not None: w.dialogs.notify(f"三维视图加载失败：{load_err}", kind="error", duration_ms=10000)
            else: w.dialogs.notify("三维视图不可用；场图、计算结果和数据导出仍可使用。", kind="warn", duration_ms=10000)
            self.update_tab_visibility()
        self.prepare_3d(ready)

    def switch_tab(self, tab: str, *, foreground=True):
        w = self.window
        from_qd = w.page_stack.currentWidget() is w.quick_design
        if from_qd and not foreground: return
        combo = getattr(w, "combo_2d_field", None)
        if tab == "result": tab = "3d" if self.result_view == "3d" else "2d_view"
        if tab == "2d_view": tab = self.resolve_2d_view_card()
        elif tab in _2D_TAB_TO_LABEL and combo is not None and combo.currentText() != (target := _2D_TAB_TO_LABEL[tab]):
            combo.blockSignals(True); combo.setCurrentText(target); combo.blockSignals(False); w._paint_2d_seg()
        if tab == "3d" and not self.volume_ready:
            if self.canvas_tab_availability().get("3d"): self.request_3d_view()
            return
        if not self.requested_3d_background: self.requested_3d_result = self.requested_3d_action = None
        if self.split_tabs:
            self.split_tabs = None
            from tm1.applications.gui.ui.builders.canvas import _relayout_canvas_cards
            _relayout_canvas_cards(w, 1)
        if not self.canvas_tab_availability().get(tab, False): tab = "layout"
        if from_qd: w.page_stack.setCurrentWidget(w._workbench_canvas)

        same_tab = tab == self.active_tab and not from_qd
        self.active_tab = tab
        self._sync_shell_header("opt" if tab == "pareto" else ("result" if tab in _RESULT_TABS else "run"))

        from tm1.applications.gui.ui.builders.canvas import refresh_field_controls
        if hasattr(w, "_field_phase_seg"): refresh_field_controls(w)
        if hasattr(w, "result_export"): w.result_export.refresh_export_button()
        if same_tab and not self.split_tabs:
            card = getattr(w, "_canvas_cards", {}).get(tab)
            if card is not None and card.isVisible() and (tab not in _FIELD_TABS or tab in w.cache.get_drawn_tabs()): return

        if tab in _FIELD_TABS:
            from tm1.applications.gui.ui.plotting.plot_2d_results import ensure_result_plot
            if not ensure_result_plot(w, tab): w._canvas_cards[tab].hide(); self.switch_tab("layout"); return

        drawn = w.cache.get_drawn_tabs()
        viewport = scroll.viewport() if (scroll := getattr(w, "_canvas_scroll", None)) is not None else None
        updates_enabled = viewport.updatesEnabled() if viewport is not None else False
        if viewport is not None: viewport.setUpdatesEnabled(False)
        try:
            for key in ("temp", "pres", "vel", "layout", "pareto", "3d"):
                if key != tab and (card := w._canvas_cards.get(key)):
                    card.hide()
                    if self.active_tab != tab: return
            if (fs := getattr(w, "_2d_field_seg", None)) is not None: fs.setVisible(tab in _RESULT_TABS)
            if tab in _RESULT_TABS:
                self.result_view = "3d" if tab == "3d" else "2d"
                if (paint := getattr(w, "_paint_result_seg", None)) is not None: paint()

            target_card, showed_any = w._canvas_cards.get(tab), False
            if target_card and (tab == "pareto" or w.cache.has_any_results() or tab in drawn):
                target_card.show()
                if self.active_tab != tab: return
                if (fit := getattr(w, "_fit_3d_card_to_viewport", None)) is not None: fit()
                showed_any = True
            elif tab == "3d" and target_card:
                target_card.hide()
            if hasattr(w, "_empty_state_label"): w._empty_state_label.setVisible(not showed_any)
            if w.cache.has_any_results():
                try: w.results.refresh_summary()
                except Exception: pass
            try:
                from tm1.applications.gui.ui.builders.sidebar import update_result_sidebar_visibility
                update_result_sidebar_visibility(w)
            except Exception: pass
            w._hover_label.setText("")
            if (fn := getattr(w, "_refresh_workbench_navigation", None)) is not None: fn()
        finally:
            if viewport is not None: viewport.setUpdatesEnabled(updates_enabled)

    def on_hover(self, event):
        from time import monotonic
        w, now = self.window, monotonic()
        if now - self.last_hover_time < 0.033: return
        self.last_hover_time = now
        if (inspector := getattr(w, "_coord_inspector", None)) is not None and inspector.isVisible():
            try: inspector.update_from_event(event)
            except Exception: pass
        if event.inaxes is None or event.xdata is None or event.ydata is None: w._hover_label.setText(""); return
        canvas = event.canvas
        if not (hd := getattr(canvas, "_hover_data", None)): return
        x_mm, y_mm = event.xdata, event.ydata
        import numpy as np
        from tm1.applications.gui.ui.plotting.matplotlib_canvas import cell_index_mm
        i = cell_index_mm(x_mm, hd.get("dx_arr", np.full(hd["Nx"], hd["L"] / hd["Nx"])))
        j = cell_index_mm(y_mm, hd.get("dy_arr", np.full(hd["Ny"], hd["H"] / hd["Ny"])))

        cache_key, cached = id(canvas.axes), getattr(canvas, "_axes_flat_cache", None)
        if cached is None or cached[0] != cache_key:
            axes = [ax for row in canvas.axes for ax in row]; canvas._axes_flat_cache = (cache_key, axes)
        else:
            axes = cached[1]
        ax_idx = next((k for k, ax in enumerate(axes) if event.inaxes is ax), -1)
        if not (0 <= ax_idx < len(hd["fields"])):
            w._hover_label.setText(f"<i>x</i>={x_mm:.1f}\u202fmm, <i>y</i>={y_mm:.1f}\u202fmm"); return
        name = hd["names"][ax_idx]
        if "_" in name:
            head, sub = name.split("_", 1); name = f"<i>{head}</i><sub>{sub}</sub>"
        w._hover_label.setText(f"<i>x</i>={x_mm:.1f}\u202fmm, <i>y</i>={y_mm:.1f}\u202fmm  |  Cell ({i},{j}): {name} = {hd['fields'][ax_idx][i, j]:{hd['fmt']}}\u202f{hd['unit']}")

    def on_canvas_click(self, event):
        if getattr(event, "button", None) != 1 or event.inaxes is None or event.xdata is None or event.ydata is None: return
        canvas = self.canvas_for_key(self.active_tab)
        if canvas is None or not getattr(canvas, "axes", None) or event.inaxes not in [ax for row in canvas.axes for ax in row]: return
        if not isinstance(hd := getattr(canvas, "_hover_data", None), dict): return
        x_mm, y_mm = float(event.xdata), float(event.ydata)
        if 0.0 <= x_mm <= float(hd.get("L", 0.0)) * 1000.0 and 0.0 <= y_mm <= float(hd.get("H", 0.0)) * 1000.0:
            from tm1.applications.gui.ui.builders.sidebar import add_sample_point
            add_sample_point(self.window, x_mm, y_mm)

    def _open_detached_dialog(self, title: str, widget: QWidget, on_reattach) -> QDialog:
        dlg = QDialog(self.window); dlg.setWindowTitle(title); dlg.resize(1200, 800); dlg.setModal(False)
        dlg.setStyleSheet(f"QDialog {{ background: {get_theme()['window']}; }}")
        widget.setParent(None); _box(QVBoxLayout, dlg, (4, 4, 4, 4)).addWidget(widget)
        def _on_close(ev):
            try: on_reattach()
            except (RuntimeError, AttributeError): pass
            ev.accept()
        dlg.closeEvent = _on_close; dlg.show()
        return dlg

    def detach_3d_window(self):
        w = self.window
        if (panel := getattr(w, "canvas_3d", None)) is None:
            QMessageBox.information(w, "三维视图", "三维视图尚未初始化，请先切换到“三维”视图。"); return
        if self.detached_volume is not None: self.detached_volume.raise_(); self.detached_volume.activateWindow(); return
        card = w._canvas_cards.get("3d") if hasattr(w, "_canvas_cards") else None
        self.volume_parent_layout = card.layout() if card is not None else None
        self.detached_volume = self._open_detached_dialog("SJTU-TPMSHX — 三维视图（独立窗口）", panel, self.reattach_3d_window)
        w.dialogs.notify("三维视图已分离 — 关闭窗口自动放回。", kind="info", duration_ms=5000)

    def reattach_3d_window(self):
        w, dlg, panel = self.window, self.detached_volume, getattr(self.window, "canvas_3d", None)
        if dlg is None or panel is None: return
        if self.volume_parent_layout is not None: panel.setParent(None); self.volume_parent_layout.addWidget(panel)
        self.detached_volume = None
        try: dlg.close()
        except Exception: pass
        w.dialogs.notify("三维视图已放回主窗口。", kind="info", duration_ms=TOAST_MS_SHORT)

    def canvas_for_key(self, key):
        w = self.window
        return {"temp": getattr(w, "canvas_temp", None), "pres": getattr(w, "canvas_pres", None), "vel": getattr(w, "canvas_vel", None), "layout": getattr(w, "canvas_layout", None), "pareto": w.optimization.pareto_canvas}.get(key)

    def _replace_pareto_tab(self, page, replacement):
        tabs = self.window.optimization.result_tabs; idx = tabs.indexOf(page)
        tabs.insertTab(idx, replacement, tabs.tabText(idx))
        if tabs.currentWidget() is page: tabs.setCurrentWidget(replacement)
        tabs.removeTab(idx + 1)

    def detach_canvas(self, key):
        w = self.window
        if key == "3d": self.detach_3d_window(); return
        if (canvas := self.canvas_for_key(key)) is None: return
        if key in _FIELD_TABS:
            from tm1.applications.gui.ui.plotting.plot_2d_results import ensure_result_plot
            if not ensure_result_plot(w, key): return
        if self.detached_canvases.get(key) is not None: self.detached_canvases[key].raise_(); return
        placeholder = QWidget() if key == "pareto" else None
        if placeholder is not None: self._replace_pareto_tab(canvas, placeholder)
        dlg = self._open_detached_dialog(f"SJTU-TPMSHX — {key}（独立窗口）", canvas, lambda _k=key: self.reattach_canvas(_k))
        if placeholder is not None: dlg.pareto_placeholder = placeholder
        canvas.show(); self.detached_canvases[key] = dlg
        w.dialogs.notify(f"{key} 画布已分离 — 关闭窗口自动放回。", kind="info", duration_ms=5000)

    def reattach_canvas(self, key):
        w = self.window
        if key == "3d": self.reattach_3d_window(); return
        dlg, canvas = self.detached_canvases.pop(key, None), self.canvas_for_key(key)
        if dlg is None or canvas is None: return
        if key == "pareto": self._replace_pareto_tab(dlg.pareto_placeholder, canvas); dlg.pareto_placeholder.deleteLater()
        else: w._canvas_cards[key].layout().addWidget(canvas)
        try: dlg.close()
        except Exception: pass
        w.dialogs.notify(f"{key} 画布已放回主窗口。", kind="info", duration_ms=TOAST_MS_SHORT)
