from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QMenu, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from tm1.applications.gui.ui.builders.canvas import _attach_canvas_menu, _make_btn, build_canvas_area
from tm1.applications.gui.ui.builders.domain import build_domain_sections
from tm1.applications.gui.ui.builders.fluids import build_fluid_sections
from tm1.applications.gui.ui.builders.sidebar import _active_shell_page, build_result_drawer_content, refresh_header_status, refresh_stale_indicator
from tm1.applications.gui.ui.widgets.inspector_drawer import CollapsibleBand, InspectorDrawer
from tm1.applications.gui.ui.widgets.nav_rail import ExpandedNavRail, NavRail, _box, _paint_rounded_card
from tm1.applications.gui.ui.widgets.readout_strip import ReadoutStrip
from tm1.applications.gui.ui.theme.theme import RADIUS_CARD, get_theme, seg_styles

class _WorkbenchSheet(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("workbenchSheet"); self.setStyleSheet("QFrame#workbenchSheet { background: transparent; border: none; }")
    def paintEvent(self, event) -> None:
        t = get_theme(); _paint_rounded_card(self, t["canvas"], t["border"], float(RADIUS_CARD))

class _RailScrim(QWidget):
    def __init__(self, on_click, parent: QWidget | None = None) -> None:
        super().__init__(parent); self._on_click = on_click; self.hide()
    def paintEvent(self, event) -> None:
        p = QPainter(self); p.fillRect(self.rect(), QColor(*get_theme()["scrim"])); p.end()
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton: self._on_click(); event.accept(); return
        super().mousePressEvent(event)

def _menu_exec(window, menu: QMenu, anchor_attr: str) -> None:
    anchor = getattr(window, anchor_attr, None)
    menu.exec(anchor.mapToGlobal(anchor.rect().bottomLeft()) if anchor is not None else window.mapToGlobal(window.rect().center()))

def _show_load_menu(window) -> None:
    menu = QMenu(window)
    menu.addAction("加载配置文件…", window.case_files.load_config)
    menu.addAction("打开已保存结果…", lambda: window.results.open_result_file())
    menu.addAction("继续已保存的计算…", lambda: window.single_run.resume())
    menu.addSeparator()
    for ws in window.case_files.WORKSPACES:
        menu.addAction(f"{'✓ ' if ws == window.case_files.active_workspace else '   '}工作区 {ws}", lambda _c=False, n=ws: window.case_files.switch_workspace(n))
    _menu_exec(window, menu, "btn_recent")

def _show_save_menu(window) -> None:
    menu = QMenu(window)
    menu.addAction("保存配置文件…", window.case_files.save_config)
    menu.addAction("保存当前为预设…", window.case_files.save_current_as_preset)
    menu.addSeparator()
    menu.addAction("导出当前视图图片…", window.result_export.export_figure).setEnabled(bool(getattr(window, "btn_export", None) and window.btn_export.isEnabled()))
    menu.addAction("导出完整计算数据…", window.result_export.export_results).setEnabled(window.cache.has_any_results())
    menu.addSeparator()
    menu.addAction("打开运行目录", lambda: window.dialogs.open_output_folder()).setEnabled(window.dialogs.resolve_output_directory() is not None)
    _menu_exec(window, menu, "btn_save")

def build_ui(window):
    from tm1.applications.gui.ui.widgets.field_factory import default_factory
    from tm1.applications.gui.ui.panels.optimize_panel import OptimizationPage
    from tm1.applications.gui.ui.panels.quick_design_panel import QuickDesignPage

    t, theme = default_factory().theme, get_theme()
    cw = window.centralWidget(); cw.setStyleSheet(f"background: {theme['window']}; color: {theme['fg']};")
    outer = _box(QHBoxLayout, cw)

    nav_rail = window.nav_rail = NavRail(active_page="run", parent=cw)
    outer.addWidget(nav_rail)
    for attr, key in (("btn_tab_layout", "run"), ("btn_tab_result", "result"), ("btn_tab_pareto", "opt"), ("btn_quick_design", "qd")):
        setattr(window, attr, nav_rail.page_button(key))
    for attr, key in (("btn_command_search", "search"), ("btn_recent", "open"), ("btn_save", "save"), ("btn_more", "more")):
        setattr(window, attr, nav_rail.action_button(key))
    nav_rail.set_page_enabled("result", False)

    drawer = build_param_tabs(window)
    window.optimization, window.quick_design = OptimizationPage(window), QuickDesignPage(window)
    for page in (window.optimization, window.quick_design):
        for title_text, tab_body in page.drawer_tabs(): drawer.add_tab(title_text, tab_body)
    window.appearance._active_drawer_page = None; window.appearance.sync_drawer_visibility()
    canvas = window._workbench_canvas = build_canvas_area(window)

    def _on_nav_page(key: str) -> None:
        if window.appearance.is_rail_expanded(): window.appearance.set_rail_expanded(False)
        if key == "qd": window.workbench.show_quick_design()
        else: window.workbench.switch_tab({"run": "layout", "result": "result", "opt": "pareto"}[key])

    nav_actions = {
        "open": lambda: _show_load_menu(window), "save": lambda: _show_save_menu(window),
        "more": window.appearance.show_settings_popover, "expand": window.appearance.toggle_rail,
    }
    nav_rail.page_selected.connect(_on_nav_page)
    nav_rail.page_split_requested.connect(lambda k: (tgt := {"run": "layout", "result": "result", "opt": "pareto"}.get(k)) and window.workbench.split_with_current(tgt))
    nav_rail.action_triggered.connect(lambda k: (fn := nav_actions.get(k)) and fn())
    for pk, tk in (("run", "layout"), ("opt", "pareto")): _attach_canvas_menu(window, nav_rail.page_button(pk), tk)

    right_col = _box(QVBoxLayout, margins=(0, 8, 8, 8), spacing=8)
    header = QWidget(); header.setObjectName("workbenchHeader"); header.setFixedHeight(36)
    header.setStyleSheet("QWidget#workbenchHeader { background: transparent; border: none; }")
    h_lay = _box(QHBoxLayout, header, (4, 0, 4, 0), 8)

    window._page_title = QLabel("算例计算")
    window._page_title.setStyleSheet(f"color: {theme['fg']}; font-size: 13pt; font-weight: 600; background: transparent; border: none;")
    h_lay.addWidget(window._page_title)
    window.btn_run_info = _make_btn("●  尚未计算  ▾", height=28, tip="查看当前运行信息、求解状态、日志、诊断与运行目录", on_click=window.dialogs.show_solve_log)
    h_lay.addWidget(window.btn_run_info)

    opt_badge, opt_resume, opt_pause, opt_cancel, opt_start = window.optimization.header_widgets()
    qd_badge, qd_export, qd_cancel, qd_run = window.quick_design.header_widgets()
    for badge in (opt_badge, qd_badge): badge.hide(); h_lay.addWidget(badge)
    h_lay.addStretch(1)

    window.btn_update_geometry = _make_btn("更新几何", height=30, style=t.style("BTN_SECONDARY"), icon_name="box", icon_color=theme["sub"], tip="按当前参数重绘芯体外形和进出口位置", on_click=window._draw_layout)
    window.btn_compute = _make_btn("开始计算", height=30, style=t.style("BTN_PRIMARY"), icon_name="play", icon_color=theme["primary_fg"], icon_size=14, tip="开始算例计算 (Ctrl+R)", on_click=window.single_run.toggle)
    window.btn_export.setFixedHeight(30); window.btn_export.apply_button_style(t.style("BTN_SECONDARY")); window.btn_export.hide()
    for w in (window.btn_update_geometry, window.btn_compute, window.btn_export): h_lay.addWidget(w)
    for b in (opt_resume, opt_pause, opt_cancel, opt_start, qd_export, qd_cancel, qd_run): b.hide(); h_lay.addWidget(b)

    window.optimization.attach_to_shell(); window.quick_design.attach_to_shell(); refresh_header_status(window)
    btn_drawer = window.btn_toggle_drawer = window.btn_collapse_parameters = _make_btn(
        "检查器", height=30, checkable=True, checked=True, style=t.style("BTN_TERTIARY"),
        icon_name="panel-left-close", icon_color=theme["sub"], tip="收起检查器  Ctrl+]", on_click=window.appearance.toggle_drawer,
    )
    h_lay.addWidget(btn_drawer); right_col.addWidget(header)

    workspace_row = _box(QHBoxLayout, spacing=8)
    sheet = window._workbench_sheet = _WorkbenchSheet()
    sheet_lay = _box(QVBoxLayout, sheet, (1, 1, 1, 1))
    window.page_stack = QStackedWidget(); window.page_stack.addWidget(canvas); window.page_stack.addWidget(window.quick_design)
    sheet_lay.addWidget(window.page_stack, 1)
    window.readout_strip = ReadoutStrip(); window.readout_strip.hide(); sheet_lay.addWidget(window.readout_strip, 0)
    workspace_row.addWidget(sheet, 1); workspace_row.addWidget(drawer, 0)
    right_col.addLayout(workspace_row, 1); outer.addLayout(right_col, 1)

    window._rail_scrim = _RailScrim(lambda: window.appearance.set_rail_expanded(False), parent=cw)
    expanded = window.expanded_nav_rail = ExpandedNavRail(
        active_page="run", workspaces=window.case_files.WORKSPACES, active_workspace=window.case_files.active_workspace, parent=cw,
    )
    expanded.set_page_enabled("result", False); expanded.hide()
    expanded.page_selected.connect(_on_nav_page)
    expanded.action_triggered.connect(lambda k: (fn := nav_actions.get(k)) and fn())
    expanded.workspace_selected.connect(lambda n: (window.appearance.set_rail_expanded(False), window.case_files.switch_workspace(n)))
    expanded.collapse_requested.connect(lambda: window.appearance.set_rail_expanded(False))

    def refresh_navigation():
        active_key = _active_shell_page(window)
        nav_rail.set_active_page(active_key); expanded.set_active_page(active_key)
        expanded.set_workspaces(window.case_files.WORKSPACES, window.case_files.active_workspace)
        has_result = window.cache.has_any_results()
        d = window.results.summary() if has_result else {}
        dots: dict[str, str | None] = {}; page_meta: dict[str, tuple[str | None, str]] = {}

        if not window.single_run.is_idle():
            dots["run"] = "run"; page_meta["run"] = ("run", "求解中")
        elif has_result:
            dots["result"] = "err" if d.get("converged") is False else ("warn" if (d.get("warnings") or d.get("extrap")) else "ok")
        if has_result: page_meta["result"] = (dots.get("result"), str(d.get("mode", "")).upper())

        if not window.optimization.is_idle():
            dots["opt"] = "run"; page_meta["opt"] = ("run", "搜索中")
        elif isinstance(rep := getattr(window.optimization, "report", None), dict):
            base_fail, st = (rep.get("baseline") or {}).get("status") == "failed", rep.get("status")
            n_feas, n_tot = rep.get("n_feasible"), len(rep.get("history") or ())
            if base_fail or st == "failed":
                dots["opt"] = "err"; page_meta["opt"] = ("err", "基准失败" if base_fail else "失败")
            else:
                if st in ("cancelled", "paused"): dots["opt"] = "warn"
                elif rep.get("n_usable", 0) > 0: dots["opt"] = "ok"
                if isinstance(n_feas, int) and n_feas > 0: page_meta["opt"] = ("ok", f"{n_feas} 可行")
                elif n_tot > 0: page_meta["opt"] = (dots.get("opt") or "ok", f"{n_tot} 方案")

        if not window.quick_design.is_idle():
            dots["qd"] = "run"; page_meta["qd"] = ("run", "筛选中")
        elif isinstance(qd := getattr(window.quick_design, "last_result", None), dict):
            feas, all_c = qd.get("feasible") or (), qd.get("all") or ()
            if qd.get("partial") and qd.get("termination_reason") == "failed": dots["qd"] = "err"
            elif qd.get("partial") or (not feas and all_c): dots["qd"] = "warn"
            elif feas: dots["qd"] = "ok"
            if feas: page_meta["qd"] = (dots.get("qd") or "ok", f"{len(feas)} 可行")
            elif all_c: page_meta["qd"] = ("warn", "0 可行")

        nav_rail.set_status_dots(dots); expanded.set_page_meta(page_meta)

    window._refresh_workbench_navigation = refresh_navigation
    refresh_navigation()

def refresh_group_badges(window):
    from tm1.applications.gui.ui.shell.window_config import blank_second_span, inlet_input_active
    if not (bands := getattr(window, "_drawer_bands", None)): return
    tab_totals, counts = {0: 0, 1: 0, 2: 0}, {}
    for key, (tab_idx, band) in bands.items():
        body = band._body
        n = sum(
            1 for name in window.case_files.SESSION_LINE_EDITS
            if inlet_input_active(window, name) and (le := getattr(window, name, None)) is not None
            and body.isAncestorOf(le) and le.isVisibleTo(body)
            and (le.property("inpError") == "true" or (not le.text().strip() and not blank_second_span(window, name)))
        )
        counts[key] = n; band.set_badge_count(n); tab_totals[tab_idx] = tab_totals.get(tab_idx, 0) + n
    window._group_badge_counts = counts
    if (drawer := getattr(window, "inspector_drawer", None)) is not None:
        for idx, total in tab_totals.items(): drawer.tab_strip.set_tab_badge(idx, total)
    refresh_stale_indicator(window)

def build_param_tabs(window) -> InspectorDrawer:
    staging = QWidget(); staging_lay = _box(QVBoxLayout, staging)
    build_domain_sections(window, staging_lay); build_fluid_sections(window, staging_lay)
    window._zone_panel = build_page_zones(window)
    sec = window._ia_sections

    def _pack_page(keys: tuple[str, ...]) -> QWidget:
        page = QWidget(); page.setStyleSheet("background: transparent;")
        lay = _box(QVBoxLayout, page)
        for k in keys:
            if (w := sec.get(k)) is not None: lay.addWidget(w)
        lay.addStretch(1)
        return page

    geo_page = _pack_page(("domain_geometry", "tpms_structure", "tpms_computed"))
    boundary_page = _pack_page(("fluids_row",))
    solver_page = _pack_page(("grid_rect", "df_method", "sco2_nu", "correlation_policy", "compute_resources"))
    result_page = build_result_drawer_content(window)

    window._drawer_bands = {}
    for tab_idx, keys in (
        (0, ("domain_geometry", "tpms_structure", "tpms_computed")), (1, ("fluid_a", "pipe_a", "fluid_b", "pipe_b")),
        (2, ("grid_rect", "df_method", "sco2_nu", "correlation_policy", "compute_resources")),
    ):
        for key in keys:
            if isinstance(w := sec.get(key), CollapsibleBand): window._drawer_bands[key] = (tab_idx, w)

    def _on_band_toggled(expanded: bool):
        if expanded:
            try:
                from tm1.applications.gui.ui.builders.domain import _on_dim_changed
                _on_dim_changed(window)
            except Exception: pass
        refresh_group_badges(window)
    for _, band in window._drawer_bands.values(): band.toggled.connect(_on_band_toggled)

    drawer = window.inspector_drawer = window._param_panel = InspectorDrawer(
        tabs=(("几何", geo_page), ("边界", boundary_page), ("求解", solver_page), ("结果", result_page)),
        current_index=0, opened=window.appearance.is_drawer_open("run"),
    )
    window._param_page = window.appearance.drawer_tab_for("run")

    theme = get_theme()
    subbar = QWidget(); subbar.setStyleSheet(f"background: {theme['panel']}; border: none;")
    sb_lay = _box(QHBoxLayout, subbar, (16, 6, 16, 6), 4)
    _, sub_on, sub_off = seg_styles(theme, font_size="11px", pad="2px 10px")
    sub_btns: list[QPushButton] = []

    def _sync_result_param_btns() -> None:
        cur = getattr(window, "_param_page", 0)
        for j, b in enumerate(sub_btns): b.setChecked(j == cur); b.setStyleSheet(sub_on if j == cur else sub_off)

    def _pick_result_param(idx: int) -> None:
        window._param_page = idx; drawer.set_stack_index(idx); _sync_result_param_btns()

    for idx, cap in enumerate(("几何", "边界", "求解")):
        btn = _make_btn(cap, height=22, checkable=True, on_click=lambda _c=False, i=idx: _pick_result_param(i))
        sb_lay.addWidget(btn); sub_btns.append(btn)
    sb_lay.addStretch(1); subbar.hide(); drawer.layout().insertWidget(2, subbar)
    window._result_param_subbar, window._sync_result_param_btns = subbar, _sync_result_param_btns
    _sync_result_param_btns()

    drawer.tab_changed.connect(window.appearance.record_drawer_tab)
    drawer.close_requested.connect(lambda: window.appearance.set_drawer_open(False))

    def select_param_page(index: int) -> None:
        idx = window._param_page = max(0, min(2, int(index)))
        if window.workbench.active_tab in ("temp", "pres", "vel", "3d"):
            drawer.set_strip_entries([("结果", 3), ("参数", idx)], active_strip_index=1)
            window.appearance.record_drawer_tab(1); _sync_result_param_btns()
        else:
            drawer.set_current_index(idx); window.appearance.record_drawer_tab(idx)
        if hasattr(window, "_refresh_workbench_navigation"): window._refresh_workbench_navigation()

    window._select_param_page = select_param_page
    window.appearance.sync_drawer_visibility(); refresh_group_badges(window)
    return drawer

def reveal_parameter(window, widget):
    if (drawer := getattr(window, "inspector_drawer", None)) is None: return
    if not window.appearance.is_drawer_open(): window.appearance.set_drawer_open(True)
    for idx, side in enumerate(("A", "B")):
        if (page := getattr(window, "_fluid_side_pages", {}).get(side)) is not None and page.isAncestorOf(widget):
            window._select_fluid_side(idx); break
    for tab_idx, band in getattr(window, "_drawer_bands", {}).values():
        if band.isAncestorOf(widget):
            window._select_param_page(tab_idx); band.set_expanded(True)
            if isinstance(scroll := drawer._stack.widget(tab_idx), QScrollArea): scroll.ensureWidgetVisible(widget)
            break

def build_page_zones(window):
    from tm1.applications.gui.ui.widgets.delegates import SelectAllDelegate
    from tm1.applications.gui.ui.widgets.field_factory import default_factory

    t, _t = default_factory().theme, get_theme()
    scroll = QScrollArea(); scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setStyleSheet("border: none; background: transparent;")
    w = QWidget(); w.setStyleSheet(f"background: {t.style('BG')};")
    lay = _box(QVBoxLayout, w, (6, 4, 8, 6), 12)

    sec_zone = QWidget(); sec_zone.setStyleSheet("background: transparent;")
    cz_frame = QFrame(); cz_frame.setStyleSheet(t.style("F_NEUTRAL"))
    g_zone = QGridLayout(cz_frame)
    g_zone.setContentsMargins(12, 10, 12, 10); g_zone.setVerticalSpacing(8); g_zone.setHorizontalSpacing(10)
    g_zone.setColumnStretch(0, 3); g_zone.setColumnStretch(1, 2)
    _box(QVBoxLayout, sec_zone, (0, 4, 0, 0)).addWidget(cz_frame); lay.addWidget(sec_zone)

    chk = window.chk_zones = QCheckBox("Enable zone partitioning"); chk.setChecked(False)
    chk.setStyleSheet(
        f"QCheckBox {{ color: {_t['fg']}; font-size: 10pt; font-weight: bold; background: transparent; spacing: 8px; }}"
        f"QCheckBox::indicator {{ width: 16px; height: 16px; border: 1.5px solid {_t['chk_indicator_border']}; border-radius: 3px; background: {_t['chk_bg']}; }}"
        f"QCheckBox::indicator:hover {{ border-color: {_t['chk_hover_border']}; }}"
        f"QCheckBox::indicator:checked {{ background: {_t['chk_checked_bg']}; border-color: {_t['chk_checked_border']}; }}QCheckBox:focus {{ outline: 0; }}"
    )
    combo = window.combo_zone_axis = QComboBox(); combo.addItems(["Along Y", "Along X", "Grid Y×X"])
    combo.setFixedHeight(32); combo.setStyleSheet(t.style("INP")); combo.currentIndexChanged.connect(window._zone_mode_changed)
    g_zone.addWidget(chk, 0, 0); g_zone.addWidget(combo, 0, 1)

    nz_row = QWidget(); nz_lay = _box(QHBoxLayout, nz_row, spacing=4); btn_tert = t.style("BTN_TERTIARY")
    def _zbtn(cap, tip, cb):
        b = _make_btn(cap, height=32, style=btn_tert, tip=tip, on_click=cb); b.setMinimumWidth(48); return b
    btn_add = _zbtn("+Row", "Add a row (split the last zone in half)", window._zone_add_row)
    btn_rm = _zbtn("-Row", "Remove the last row", window._zone_remove_row)
    window.lbl_nx = QLabel("Col:"); window.lbl_nx.setStyleSheet(t.style("LBL"))
    window.btn_add_x = _zbtn("+Col", "Add a column (split the last column in half)", window._zone_add_col)
    window.btn_rm_x = _zbtn("-Col", "Remove the last column", window._zone_remove_col)
    for xw in (window.lbl_nx, window.btn_add_x, window.btn_rm_x): xw.hide()
    for item in (btn_add, btn_rm): nz_lay.addWidget(item)
    nz_lay.addStretch()
    for item in (window.lbl_nx, window.btn_add_x, window.btn_rm_x): nz_lay.addWidget(item)
    g_zone.addWidget(nz_row, 1, 0, 1, 2); window._grid_nx = 2

    zt = window.zone_table = QTableWidget(3, 4)
    zt.setHorizontalHeaderLabels(["START %", "END %", "L [mm]", "t [mm]"])
    zt.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    zt.verticalHeader().setVisible(True); zt.verticalHeader().setDefaultSectionSize(34)
    zt.verticalHeader().setStyleSheet(
        f"QHeaderView::section {{ background: {_t['sunken']}; color: {_t['sub']}; font-family: {_t['mono_family']}; "
        f"font-size: 9pt; font-weight: 700; border: none; border-right: 1px solid {_t['border']}; padding: 0 6px; }}"
    )
    zt.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding); zt.setMinimumHeight(220)
    zt.setAlternatingRowColors(True); zt.setShowGrid(False)
    zt.horizontalHeader().setHighlightSections(False); zt.verticalHeader().setHighlightSections(False)
    window._zone_swatches = list(_t["canvas_accents"])
    zt.setStyleSheet(
        f"QTableWidget {{ background: {_t['panel']}; color: {_t['fg']}; font-size: 10pt; gridline-color: transparent; alternate-background-color: {_t['sunken']}; border: 1px solid {_t['border']}; border-radius: 6px; }}"
        f"QHeaderView::section {{ background: transparent; color: {_t['sub']}; font-size: 9pt; font-weight: 700; padding: 8px 6px; border: none; border-bottom: 1px solid {_t['border_strong']}; }}"
        f"QTableWidget::item {{ padding: 6px 10px; font-family: {_t['mono_family']}; border-right: 1px solid {_t['border']}; }}"
        f"QTableWidget::item:hover {{ background: {_t['hover']}; }}QTableWidget::item:selected {{ background: {_t['accent_soft']}; color: {_t['accent_fg']}; }}"
        f"QTableCornerButton::section {{ background: {_t['sunken']}; border: none; }}"
    )
    zt.setItemDelegate(SelectAllDelegate(zt))

    def _repaint_zone_swatches():
        pal = window._zone_swatches
        for r in range(zt.rowCount()):
            item = QTableWidgetItem(f" ● #{r + 1} "); item.setForeground(QBrush(QColor(pal[r % len(pal)])))
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter); zt.setVerticalHeaderItem(r, item)
    window._repaint_zone_swatches = _repaint_zone_swatches
    zt.model().rowsInserted.connect(lambda *_: _repaint_zone_swatches())
    zt.model().rowsRemoved.connect(lambda *_: _repaint_zone_swatches())
    window._zone_init_1d(3); _repaint_zone_swatches(); g_zone.addWidget(zt, 2, 0, 1, 2)

    def _toggle_zone_table(checked):
        for wz in (zt, nz_row, combo):
            try: wz.setVisible(checked)
            except Exception: pass
    chk.toggled.connect(_toggle_zone_table); _toggle_zone_table(False)
    zt.setEditTriggers(
        QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.SelectedClicked
        | QAbstractItemView.EditTrigger.EditKeyPressed | QAbstractItemView.EditTrigger.AnyKeyPressed
    )

    def _zone_cell_validate(row, col):
        if (item := zt.item(row, col)) is None: return
        txt = item.text().strip()
        if txt.startswith("="):
            from tm1.applications.gui.ui.widgets.expr_eval import eval_expr
            if (val := eval_expr(txt[1:])) is not None:
                zt.blockSignals(True); item.setText(f"{val:.6g}"); zt.blockSignals(False); txt = item.text().strip()
        pct_cols = zt.columnCount() - 2
        try: v = float(txt); bad = (v < 0 or v > 100) if col < pct_cols else (v <= 0)
        except Exception: bad = True
        new = "true" if bad else "false"
        if item.data(Qt.ItemDataRole.UserRole + 1) != new: item.setData(Qt.ItemDataRole.UserRole + 1, new)
        item.setBackground(QBrush(QColor(get_theme()["err_soft"])) if bad else QBrush())
        item.setToolTip(("Value out of range" if col < pct_cols else "Value must be > 0") if bad else "")
    zt.cellChanged.connect(_zone_cell_validate)

    def _preview():
        window._draw_layout()
        try: window.workbench.switch_tab("layout")
        except Exception: pass
    lay.addWidget(_make_btn("预览布局  ↗", height=28, style=t.style("BTN_SECONDARY"), tip="在算例画布上预览分区布局", on_click=_preview))
    lay.addStretch(); scroll.setWidget(w)
    return scroll
