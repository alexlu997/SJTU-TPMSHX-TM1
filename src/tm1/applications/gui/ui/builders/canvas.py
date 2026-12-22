from __future__ import annotations

import os

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout, QMenu,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

from tm1.postprocess.result_display import PANEL_FIELD_SPECS

from tm1.applications.gui.ui.builders.base import MenuToolButton
from tm1.applications.gui.ui.builders.sidebar import update_result_sidebar_visibility
from tm1.applications.gui.ui.theme.colormap_popover import ColormapPopover
from tm1.applications.gui.ui.theme.icons import icon
from tm1.applications.gui.ui.plotting.matplotlib_canvas import MatplotlibCanvas
from tm1.applications.gui.ui.widgets.nav_rail import _box
from tm1.applications.gui.ui.theme.responsive import ResponsiveRow
from tm1.applications.gui.ui.theme.theme import RADIUS_CARD, RADIUS_INPUT, get_theme, resolve_cmap, seg_styles, set_cmap

_TAB_TO_QUANTITY = {"temp": ("temperature", "温度"), "vel": ("speed", "速度"), "pres": ("pressure", "压力")}
_QTY_LABELS = {"temperature": "温度", "speed": "速度", "pressure": "压力", "design": "胞元"}
_QTY_KEYS = ("temperature", "speed", "pressure", "design")
_PHASE_CODE_FOR_VAL = {0: "A", 1: "B", 2: "solid"}

def _active_3d_panel(window):
    tab = window.workbench.active_tab
    if tab == "3d": return getattr(window, "canvas_3d", None)
    if tab == "pareto" and (opt := getattr(window, "optimization", None)) is not None and opt.result_tabs.currentWidget() is opt.volume_host:
        return opt.volume_panel
    return None

def _available_3d_panel_fields(window) -> set[str]:
    return set(panel.available_fields()) if (panel := _active_3d_panel(window)) is not None else set()

def _resolve_3d_panel_field(avail: set[str], quantity: str, preferred_phase: str | None = None, *, exact_phase: bool = False) -> str | None:
    if preferred_phase is not None:
        if (hit := next((k for k, s in PANEL_FIELD_SPECS.items() if k in avail and s.quantity == quantity and s.phase == preferred_phase), None)) is not None:
            return hit
        if exact_phase: return None
    return next((k for k, s in PANEL_FIELD_SPECS.items() if k in avail and s.quantity == quantity), None)

def _select_3d_header_field(window, *, quantity: str | None = None, phase_code: str | None = None, field_key: str | None = None) -> bool:
    if (panel := _active_3d_panel(window)) is None: return False
    avail = set(panel.available_fields())
    if field_key is not None:
        target_key = field_key if field_key in avail else None
    else:
        cur = PANEL_FIELD_SPECS.get(panel.active_field())
        target_key = _resolve_3d_panel_field(
            avail, quantity or (cur.quantity if cur is not None else "temperature"),
            phase_code if phase_code is not None else (cur.phase if cur is not None else "A"), exact_phase=(phase_code is not None),
        )
    if target_key is None: return False
    ok = bool(panel.select_field(target_key))
    refresh_field_controls(window); window.result_export.refresh_export_button()
    return ok

def _active_cmap_quantity(window) -> tuple[str, str]:
    if (panel := _active_3d_panel(window)) is not None and (spec := PANEL_FIELD_SPECS.get(panel.active_field())) is not None:
        return spec.quantity, _QTY_LABELS.get(spec.quantity, "温度")
    tab = window.workbench.active_tab
    return _TAB_TO_QUANTITY[tab] if tab in _TAB_TO_QUANTITY else _TAB_TO_QUANTITY.get(window.workbench.resolve_2d_view_card(), ("temperature", "温度"))

def _apply_colormap_refresh(window) -> None:
    from tm1.applications.gui.ui.widgets.layout_drawer import refresh_last_2d_thumbnail
    from tm1.applications.gui.ui.plotting.plot_2d_results import redraw_result_fields
    redraw_result_fields(window); refresh_last_2d_thumbnail(window)
    opt = getattr(window, "optimization", None)
    for panel in (getattr(window, "canvas_3d", None), getattr(opt, "volume_panel", None) if opt is not None else None):
        if panel is not None and hasattr(panel, "refresh_colormaps"): panel.refresh_colormaps()

def _sync_colormap_popover_range(window, pop: ColormapPopover) -> None:
    panel = _active_3d_panel(window)
    field_key = panel.active_field() if panel is not None else None
    if panel is None or field_key not in PANEL_FIELD_SPECS:
        pop.set_range_controls(visible=False); return
    state = panel.color_range_state()
    limits = tuple(state["ranges"][field_key]) if field_key in state["ranges"] else panel._clim_for(field_key)
    pop.set_range_controls(visible=True, mode=state["mode"], limits=limits, unit=PANEL_FIELD_SPECS[field_key].display_unit)

def _open_colormap_popover(window) -> None:
    qty_key, qty_label = _active_cmap_quantity(window)
    pop = getattr(window, "_colormap_popover", None)
    if pop is None:
        pop = ColormapPopover(
            quantity_label=qty_label, current_colormap=resolve_cmap(qty_key),
            sync_temp_scale=window.chk_sync_colorbar_T.isChecked(),
            shared_pressure_scale=window.chk_shared_pressure_scale.isChecked(), parent=window,
        )
        def _persist_cmap(cmap_name: str | None, err_verb: str, ok_msg: str, reset_range: bool = False) -> None:
            q_key, _ = _active_cmap_quantity(window)
            if not set_cmap(q_key, cmap_name, persist=True):
                pop.set_colormap(resolve_cmap(q_key))
                QMessageBox.warning(window, "设置未保存", f"无法{err_verb}色阶设置，请检查用户配置目录。"); return
            if reset_range:
                if (panel := _active_3d_panel(window)) is not None: panel.set_color_range_mode("global")
                pop.set_colormap(resolve_cmap(q_key)); _sync_colormap_popover_range(window, pop)
            _apply_colormap_refresh(window); window.dialogs.notify(ok_msg, kind="info", duration_ms=3000)

        def _on_range_mode(mode: str) -> None:
            if (panel := _active_3d_panel(window)) is not None:
                panel.set_color_range_mode(mode); _sync_colormap_popover_range(window, pop)

        def _on_custom_range(lo: float, hi: float) -> None:
            if (panel := _active_3d_panel(window)) is None or (fk := panel.active_field()) is None: return
            try: panel.set_custom_color_range(fk, lo, hi)
            except ValueError: pass
            _sync_colormap_popover_range(window, pop)

        pop.colormap_selected.connect(lambda name: _persist_cmap(name, "写入", f"已切换色阶：{name}"))
        pop.sync_temp_scale_changed.connect(window.chk_sync_colorbar_T.setChecked)
        pop.shared_pressure_scale_changed.connect(window.chk_shared_pressure_scale.setChecked)
        pop.range_mode_changed.connect(_on_range_mode)
        pop.custom_range_changed.connect(_on_custom_range)
        pop.reset_requested.connect(lambda: _persist_cmap(None, "重置", "已恢复默认色阶", reset_range=True))
        window._colormap_popover = pop
    else:
        pop.apply_theme(get_theme()); pop.set_quantity_label(qty_label); pop.set_colormap(resolve_cmap(qty_key))
        pop.set_sync_temp_scale(window.chk_sync_colorbar_T.isChecked())
        pop.set_shared_pressure_scale(window.chk_shared_pressure_scale.isChecked())
    _sync_colormap_popover_range(window, pop); pop.popup_below(window.btn_colormap)

def _attach_canvas_menu(window, btn, key: str) -> None:
    btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    def _open_ctx(pos):
        menu = QMenu(btn)
        if window.workbench.detached_canvases.get(key) is not None:
            menu.addAction("放回主窗口").triggered.connect(lambda _c=False, k=key: window.workbench.reattach_canvas(k))
        else:
            menu.addAction("在新窗口中打开").triggered.connect(lambda _c=False, k=key: window.workbench.detach_canvas(k))
        menu.exec(btn.mapToGlobal(pos))
    btn.customContextMenuRequested.connect(_open_ctx)

def _make_btn(
    text: str, *, height: int = 28, style: str = "", tip: str = "", icon_name: str = "",
    icon_color: str = "", icon_size: int = 15, checkable: bool = False, checked: bool = False,
    enabled: bool = True, hidden: bool = False, on_click=None, on_toggle=None,
) -> QPushButton:
    b = QPushButton(text); b.setFixedHeight(height); b.setCursor(Qt.CursorShape.PointingHandCursor)
    if checkable: b.setCheckable(True); b.setChecked(checked)
    if style: b.setStyleSheet(style)
    if icon_name: b.setIcon(icon(icon_name, icon_color)); b.setIconSize(QSize(icon_size, icon_size))
    if tip: b.setToolTip(tip)
    if not enabled: b.setEnabled(False)
    if hidden: b.hide()
    if on_click is not None: b.clicked.connect(on_click)
    if on_toggle is not None: b.toggled.connect(on_toggle)
    return b

def _seg_frame(shell_qss: str, name: str = "") -> tuple[QFrame, QHBoxLayout]:
    frame = QFrame()
    if name: frame.setObjectName(name)
    frame.setStyleSheet(shell_qss)
    return frame, _box(QHBoxLayout, frame, (2, 2, 2, 2), 2)

def _build_canvas_toolbar(window, vlay, t, theme):
    _t = theme
    toolbar_host = ResponsiveRow(threshold=680, spacing=8)
    toolbar_host.layout().setContentsMargins(14, 10, 14, 4)
    primary_controls, view_controls = QWidget(), QWidget()
    toolbar = _box(QHBoxLayout, primary_controls, spacing=6); toolbar.setAlignment(Qt.AlignmentFlag.AlignVCenter)
    view_toolbar = _box(QHBoxLayout, view_controls, spacing=6); view_toolbar.setAlignment(Qt.AlignmentFlag.AlignRight)
    toolbar_host.addWidget(primary_controls); toolbar_host.addWidget(view_controls)
    window._field_toolbar, window._field_primary_controls = toolbar_host, primary_controls

    seg_shell_qss, seg_on_qss, seg_off_qss = seg_styles(_t, font_size="9.5pt", pad="2px 10px", shell_border=True, disabled_fg=True)

    window.combo_2d_field = QComboBox(window)
    window.combo_2d_field.addItems(["Temperature", "Velocity |U|", "Pressure"])
    window.combo_2d_field.setEnabled(False); window.combo_2d_field.hide()
    window.combo_2d_field.currentIndexChanged.connect(
        lambda _idx: (window.workbench.switch_tab("2d_view") if window.workbench.active_tab in ("temp", "pres", "vel", "2d_view") else None, _paint_2d_seg())
    )

    field_seg, seg_lay = _seg_frame(seg_shell_qss)
    window._2d_field_btns, window._field_qty_keys = [], _QTY_KEYS
    for i, (cap, qkey) in enumerate((("温度", "temperature"), ("速度", "speed"), ("压力", "pressure"))):
        btn = _make_btn(
            cap, height=24, tip="单击切换当前视图显示物理量",
            on_click=lambda _c=False, idx=i, qty=qkey: _select_3d_header_field(window, quantity=qty) if window.workbench.active_tab == "3d" else window.combo_2d_field.setCurrentIndex(idx),
        )
        seg_lay.addWidget(btn); window._2d_field_btns.append(btn); _attach_canvas_menu(window, btn, ("temp", "vel", "pres")[i])

    for attr, cap, fk, tip in (("_3d_design_field_btn", "胞元 L", "L_mm", "单击切换三维胞元尺寸场 L"), ("_3d_wall_field_btn", "壁厚 t", "t_mm", "单击切换三维壁厚场 t")):
        btn = _make_btn(cap, height=24, tip=tip, hidden=True, on_click=lambda _c=False, k=fk: _select_3d_header_field(window, field_key=k))
        seg_lay.addWidget(btn); setattr(window, attr, btn)

    def _paint_2d_seg():
        if (panel := _active_3d_panel(window)) is not None:
            ak = panel.active_field()
            cur_qty = (spec.quantity if (spec := PANEL_FIELD_SPECS.get(ak)) is not None else None)
            for j, b in enumerate(window._2d_field_btns): b.setStyleSheet(seg_on_qss if _QTY_KEYS[j] == cur_qty else seg_off_qss)
            window._3d_design_field_btn.setStyleSheet(seg_on_qss if ak == "L_mm" else seg_off_qss)
            window._3d_wall_field_btn.setStyleSheet(seg_on_qss if ak == "t_mm" else seg_off_qss)
            return
        cur = window.combo_2d_field.currentIndex()
        for j, b in enumerate(window._2d_field_btns): b.setStyleSheet(seg_on_qss if j == cur else seg_off_qss)
        window._3d_design_field_btn.setStyleSheet(seg_off_qss); window._3d_wall_field_btn.setStyleSheet(seg_off_qss)

    _paint_2d_seg(); window._2d_field_seg, window._paint_2d_seg = field_seg, _paint_2d_seg; field_seg.hide()

    window._field_phase = getattr(window, "_field_phase", None)
    window._field_phase_seg, phase_row = _seg_frame(seg_shell_qss)
    window._field_phase_btns, window._field_phase_values = [], (0, 1, 2, None)
    def _pick_phase(_c=False, pv=None):
        if window.workbench.active_tab == "3d":
            if (code := _PHASE_CODE_FOR_VAL.get(pv)) is not None: _select_3d_header_field(window, phase_code=code)
            return
        window._field_phase = pv; refresh_field_controls(window)
        from tm1.applications.gui.ui.plotting.plot_2d_results import redraw_result_fields
        redraw_result_fields(window)
    for label, pv in (("流体 A", 0), ("流体 B", 1), ("固体", 2), ("全部", None)):
        btn = _make_btn(label, height=24, checkable=True, tip="显示该相或全部相的真实计算场；不会重新求解", on_click=lambda _c=False, v=pv: _pick_phase(_c, v))
        phase_row.addWidget(btn); window._field_phase_btns.append(btn)
    window._phase_styles = (seg_on_qss, seg_off_qss); window._field_phase_seg.hide()

    rv_seg, rv_lay = _seg_frame(seg_shell_qss, name="resultViewSwitch")
    window._result_view_switch = rv_seg
    view_qss = (
        f"QPushButton {{ border: 1px solid transparent; border-radius: 5px; padding: 2px 10px; font-size: 9.5pt; color: {_t['sub']}; background: transparent; }}"
        f"QPushButton:checked {{ background: {_t['seg_on']}; color: {_t['fg']}; border: 1px solid {_t['border']}; font-weight: 600; }}"
        f"QPushButton:hover:!checked {{ color: {_t['fg']}; }}QPushButton:disabled {{ color: {_t['tab_disabled_fg']}; background: transparent; }}"
    )
    window._result_view_btns = {}
    for key, cap in (("2d", "场图"), ("3d", "三维")):
        b = _make_btn(
            cap, height=24, checkable=True, style=view_qss, enabled=False, tip="切换结果显示方式（Ctrl+4），不改变计算维度或重新求解。",
            on_click=lambda _c=False, k=key: (setattr(window.workbench, "result_view", k), window.workbench.switch_tab("result"), window._paint_result_seg()),
        )
        rv_lay.addWidget(b); window._result_view_btns[key] = b

    btn_3d_view = window._result_view_btns["3d"]
    btn_3d_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    def _open_3d_ctx(pos):
        menu = QMenu(btn_3d_view)
        if window.workbench.detached_volume is None: menu.addAction("在新窗口中打开三维视图").triggered.connect(window.workbench.detach_3d_window)
        else: menu.addAction("放回主窗口").triggered.connect(window.workbench.reattach_3d_window)
        menu.exec(btn_3d_view.mapToGlobal(pos))
    btn_3d_view.customContextMenuRequested.connect(_open_3d_ctx)

    def _paint_result_seg():
        cur = window.workbench.result_view
        for k, b in window._result_view_btns.items(): b.setChecked(k == cur)
    _paint_result_seg(); window._paint_result_seg = _paint_result_seg; rv_seg.hide()

    def _hidden_chk(cap: str, fn) -> QCheckBox:
        chk = QCheckBox(cap, window); chk.setChecked(True); chk.hide(); chk.toggled.connect(fn); return chk
    def _set_p_scale(c: bool):
        from tm1.applications.gui.ui.plotting.plot_2d_results import redraw_result_fields
        redraw_result_fields(window)
        if window.canvas_3d is not None: window.canvas_3d.set_scale_sharing(shared_pressure=c)
    def _set_t_sync(c: bool):
        window._redraw_temp_if_ready()
        if window.canvas_3d is not None: window.canvas_3d.set_scale_sharing(sync_temp=c)
    window.chk_shared_pressure_scale = _hidden_chk("压力共用色阶", _set_p_scale)
    window.chk_sync_colorbar_T = _hidden_chk("各相使用相同温标", _set_t_sync)

    btn_tert = t.style("BTN_TERTIARY")
    window.btn_colormap = _make_btn("色阶 ▾", style=btn_tert, tip="调整色阶配色、温度共用标尺与压力共用色阶", hidden=True, on_click=lambda: _open_colormap_popover(window))
    window.btn_view_result = _make_btn("查看计算结果", style=btn_tert, icon_name="layers", icon_color=_t["sub"], enabled=False, tip="跳转到本次计算结果（Ctrl+2）", on_click=lambda: window.workbench.switch_tab("result"))
    for w in (field_seg, window._field_phase_seg, rv_seg, window.btn_colormap, window.btn_view_result): toolbar.addWidget(w)
    toolbar.addStretch(1)

    window.btn_result_summary = _make_btn(
        "摘要", checkable=True, checked=True, hidden=True, tip="显示或收起底部读数条",
        style=btn_tert + f"QPushButton:checked {{ color: {_t['fg']}; border-color: {_t['accent']}; }}",
        on_toggle=lambda _c: update_result_sidebar_visibility(window),
    )
    btn_reset_view = _make_btn("适应视图", style=btn_tert, icon_name="fit-view", icon_color=_t["sub"], tip="让当前画布适应可用空间", on_click=lambda: canvas_zoom_reset(window))
    window.btn_focus_view = _make_btn("专注", checkable=True, style=btn_tert, icon_name="maximize", icon_color=_t["sub"], tip="收起检查器与读数条，专注当前画布（F）", on_click=window.appearance.toggle_focus)
    for w in (window.btn_result_summary, btn_reset_view, window.btn_focus_view): view_toolbar.addWidget(w)

    btn_export = MenuToolButton(t.style("BTN_SECONDARY"))
    btn_export.setText("导出"); btn_export.setIcon(icon("download", _t["sub"]))
    btn_export.setToolTip("导出计算结果或当前图像（PNG / SVG / PDF）"); btn_export.setEnabled(False)
    ex_menu = QMenu(btn_export)
    ex_menu.setStyleSheet(
        f"QMenu {{ background: {_t['popover']}; color: {_t['fg']}; border: 1px solid {_t['border_strong']}; border-radius: {RADIUS_INPUT}px; padding: 4px; }}"
        f"QMenu::item {{ padding: 6px 18px; border-radius: 5px; }}QMenu::item:selected {{ background: {_t['accent_soft']}; color: {_t['accent_fg']}; }}"
    )
    window._act_export_results = ex_menu.addAction("导出完整结果 — CSV", window.result_export.export_results)
    window._act_export_figure = ex_menu.addAction("导出图像 — PNG / SVG / PDF", window.result_export.export_figure)
    window._act_copy_figure = ex_menu.addAction("复制当前图像", window.result_export.copy_figure_clipboard)
    ex_menu.aboutToShow.connect(window.result_export.refresh_export_button)
    btn_export.setMenu(ex_menu); window.btn_export = btn_export
    vlay.addWidget(toolbar_host)

def refresh_field_controls(window):
    tab = window.workbench.active_tab
    optimizing, is_result, is_field, is_3d_tab = (tab == "pareto"), (tab in ("temp", "pres", "vel", "3d")), (tab in ("temp", "pres", "vel")), (tab == "3d")
    window.appearance.sync_drawer_visibility()
    if (card := getattr(window, "_run_status_card", None)) is not None:
        card.setVisible(not window.single_run.is_idle() or (card.state in ("running", "cancelling", "error", "cancelled", "paused") and not optimizing and not window.appearance.is_focused()))
    panel_3d = _active_3d_panel(window)
    opt_3d_active = optimizing and panel_3d is not None
    window._field_toolbar.setVisible(True); window._field_primary_controls.setVisible((not optimizing) or opt_3d_active)
    if hasattr(window, "_2d_field_seg"):
        window._2d_field_seg.setVisible(is_result or opt_3d_active)
        if opt_3d_active: window._2d_field_seg.setEnabled(True)
    window._result_view_switch.setVisible(is_result); window.btn_colormap.setVisible(is_result or opt_3d_active)
    window.btn_view_result.setVisible(tab == "layout")
    if hasattr(window, "btn_update_geometry"): window.btn_update_geometry.setVisible(tab == "layout")
    if optimizing: window.optimization.refresh_setup()

    result, phase_values = window.cache.get_result("3d"), getattr(window, "_field_phase_values", (0, 1, 2, None))
    if is_3d_tab or opt_3d_active:
        avail = _available_3d_panel_fields(window)
        cur_spec = PANEL_FIELD_SPECS.get(panel_3d.active_field()) if panel_3d is not None else None
        cur_qty, cur_phase = (cur_spec.quantity, cur_spec.phase) if cur_spec is not None else (None, None)
        avail_qtys = {PANEL_FIELD_SPECS[k].quantity for k in avail if k in PANEL_FIELD_SPECS}
        for i, btn in enumerate(getattr(window, "_2d_field_btns", ())):
            btn.setVisible(not opt_3d_active); btn.setEnabled((not opt_3d_active) and (_QTY_KEYS[i] in avail_qtys))
        for attr, fk in (("_3d_design_field_btn", "L_mm"), ("_3d_wall_field_btn", "t_mm")):
            has_k = fk in avail; getattr(window, attr).setVisible(has_k); getattr(window, attr).setEnabled(has_k)
        if hasattr(window, "_paint_2d_seg"): window._paint_2d_seg()
        window._field_phase_seg.setVisible(is_result and is_3d_tab and cur_qty in ("temperature", "speed", "pressure"))
        for i, btn in enumerate(window._field_phase_btns):
            pv = phase_values[i] if i < len(phase_values) else i
            if pv is None: btn.setVisible(False); btn.setChecked(False); continue
            code = _PHASE_CODE_FOR_VAL.get(pv)
            supported = cur_qty is not None and code is not None and _resolve_3d_panel_field(avail, cur_qty, code, exact_phase=True) is not None
            btn.setVisible(pv != 2 or cur_qty == "temperature"); btn.setEnabled(supported)
            active = supported and cur_phase == code
            btn.setChecked(active); btn.setStyleSheet(window._phase_styles[0 if active else 1])
    else:
        for btn in getattr(window, "_2d_field_btns", ()): btn.setVisible(True); btn.setEnabled(True)
        window._3d_design_field_btn.setVisible(False); window._3d_wall_field_btn.setVisible(False)
        if hasattr(window, "_paint_2d_seg"): window._paint_2d_seg()
        b_src = "dir_B" if tab in ("pres", "vel") else "Tb"
        has_b = result is None or (result.fields.get(b_src) is not None or window.cache.has_field(b_src, "3d"))
        phase = getattr(window, "_field_phase", None)
        if (tab in ("pres", "vel") and phase == 2) or (phase == 1 and not has_b):
            phase = window._field_phase = 0
            from tm1.applications.gui.ui.plotting.plot_2d_results import redraw_result_fields
            redraw_result_fields(window)
        window._field_phase_seg.setVisible(is_result)
        for i, btn in enumerate(window._field_phase_btns):
            pv = phase_values[i] if i < len(phase_values) else i
            btn.setVisible(pv != 2 or tab == "temp"); btn.setEnabled(pv != 1 or has_b)
            active = phase == pv; btn.setChecked(active); btn.setStyleSheet(window._phase_styles[0 if active else 1])
    if (sc := getattr(window, "_slice_controls", None)) is not None: sc.setVisible(is_field and result is not None)

def _build_compute_progress(window, vlay, theme):
    p = window.progress = QProgressBar()
    p.setFixedHeight(3); p.setTextVisible(False); p.setValue(0); p.hide()
    p.setStyleSheet(f"QProgressBar {{ background: transparent; border: none; }}QProgressBar::chunk {{ background: {theme['prog_chunk']}; border-radius: 1px; }}")
    vlay.addWidget(p)

def _build_canvas_content(window, vlay, t):
    _t = get_theme()
    sc = window._canvas_scroll = QScrollArea()
    sc.setWidgetResizable(True); sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    sc.setStyleSheet(f"QScrollArea {{ border: none; background: {_t['canvas']}; }}" + t.style("SCROLLBAR"))

    canvas_container = QWidget(); canvas_container.setStyleSheet(f"background: {_t['canvas']};")
    canvas_lay = window._canvas_lay = QGridLayout(canvas_container)
    canvas_lay.setContentsMargins(10, 6, 10, 10); canvas_lay.setHorizontalSpacing(10); canvas_lay.setVerticalSpacing(12)

    _acc = _t["accent_fg"]
    _empty = QLabel(
        "<div style='text-align:left;'>"
        f"<p style='color:{_t['fg']}; font-size:12pt; font-weight:600; margin:0 0 14px 0;'>运行第一个算例</p>"
        f"<p style='margin:0 0 8px 0;'><span style='color:{_acc}; font-weight:700;'>1</span>&nbsp;&nbsp;在右侧检查器设置几何、边界与求解参数</p>"
        f"<p style='margin:0 0 8px 0;'><span style='color:{_acc}; font-weight:700;'>2</span>&nbsp;&nbsp;点击右上角 <b>开始计算</b>（Ctrl+R）运行求解</p>"
        f"<p style='margin:0;'><span style='color:{_acc}; font-weight:700;'>3</span>&nbsp;&nbsp;在“计算结果”查看温度、速度和压力分布与三维视图</p></div>"
    )
    _empty.setTextFormat(Qt.TextFormat.RichText); _empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
    _empty.setStyleSheet(f"color: {_t['sub']}; background: transparent; border: none; font-size: 10pt; padding: 0;")

    _empty_box = QWidget(); _empty_box.setObjectName("emptyStateCard"); _empty_box.setMaximumWidth(620)
    _empty_box.setStyleSheet(f"QWidget#emptyStateCard {{ background: {_t['panel']}; border: 1px solid {_t['border']}; border-radius: {RADIUS_CARD}px; }}")
    eb_lay = _box(QVBoxLayout, _empty_box, (40, 36, 40, 32), 16); eb_lay.addWidget(_empty)
    btn_preset = QPushButton("载入默认算例"); btn_preset.setMinimumHeight(30); btn_preset.setStyleSheet(t.style("BTN_SECONDARY"))
    btn_preset.setToolTip("载入内置上海基准算例（3D Gyroid）")
    btn_preset.clicked.connect(lambda: window.case_files.load_named_preset("Shanghai (3D Gyroid)"))
    eb_lay.addWidget(btn_preset, 0, Qt.AlignmentFlag.AlignHCenter)
    canvas_lay.addWidget(_empty_box, 0, 0, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
    window._empty_state_label, window._empty_state_preset_btn = _empty_box, btn_preset

    window.canvas_temp, window.canvas_pres, window.canvas_vel = (MatplotlibCanvas(1, 1, figsize=(12, 7)) for _ in range(3))
    window.canvas_layout = MatplotlibCanvas(1, 1, figsize=(10.5, 6.8))
    window.canvas_3d = None
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen" or os.environ.get("TPMSHX_DISABLE_3D_PANEL", "").lower() in ("1", "true", "yes"):
        window.workbench.import_error = "headless/offscreen — 3D panel skipped"

    window._canvas_default_h, window._canvas_cards, window._canvas_card_order = {}, {}, []
    window._canvas_3d_placeholder = QWidget()
    for c, key, h in (
        (window.canvas_temp, "temp", 440), (window.canvas_pres, "pres", 440), (window.canvas_vel, "vel", 440),
        (window.canvas_layout, "layout", 640), (window.optimization.pareto_canvas, "pareto", 880), (window._canvas_3d_placeholder, "3d", 1100),
    ):
        if key in ("temp", "pres", "vel"): c.fig.set_layout_engine("compressed")
        card = QFrame(); card.setObjectName("plotCard"); card.setStyleSheet("QFrame#plotCard { background: transparent; border: none; }")
        card_lay = _box(QVBoxLayout, card, (4, 4, 4, 4))
        if key == "3d": card_lay.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        if key == "pareto":
            card_lay.addWidget(window.optimization); card.setMinimumHeight(460)
        else:
            c.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding); card_lay.addWidget(c); card.setFixedHeight(h + 24)
        window._canvas_card_order.append(key); window._canvas_default_h[key] = h + 24; window._canvas_cards[key] = card
        if key != "3d": c.wheelEvent = lambda evt, k=key: canvas_wheel_zoom(window, evt, k)

    _relayout_canvas_cards(window, 1)
    for c in (window.canvas_temp, window.canvas_pres, window.canvas_vel, window.canvas_layout, window.optimization.pareto_canvas):
        c.fig.clear(); c.fig.patch.set_facecolor(_t["fig_bg"]); c.draw()
    for card in window._canvas_cards.values(): card.hide()
    window.cache.clear()
    sc.setWidget(canvas_container)

    body = _box(QVBoxLayout, spacing=4); body.addWidget(sc, 1)
    slice_controls = window._slice_controls = QWidget(); slice_controls.hide()
    slice_row = _box(QHBoxLayout, slice_controls, (24, 0, 24, 4), 12)
    slice_row.addWidget(QLabel("截面 z"))
    sl = window._slice_slider = QSlider(Qt.Orientation.Horizontal); sl.setTracking(False)
    sl.setToolTip("显示已计算的真实网格截面，不重新求解")
    sl.setStyleSheet(f"QSlider::groove:horizontal {{ background: {_t['border']}; height: 4px; }}QSlider::handle:horizontal {{ background: {_t['accent']}; width: 14px; margin: -5px 0; border-radius: 7px; }}")
    def _select_slice(idx):
        window._slice_index = idx
        from tm1.applications.gui.ui.plotting.plot_2d_results import redraw_result_fields
        redraw_result_fields(window)
    sl.valueChanged.connect(_select_slice); slice_row.addWidget(sl, 1)
    window._slice_label = QLabel(); slice_row.addWidget(window._slice_label)
    body.addWidget(slice_controls)

    from tm1.applications.gui.ui.panels.run_status import RunStatusCard
    rsc = window._run_status_card = RunStatusCard()
    rsc.cancel_requested.connect(window.single_run.cancel); rsc.pause_requested.connect(window.single_run.pause)
    rsc.log_requested.connect(window.dialogs.show_solve_log)
    body.addWidget(rsc); vlay.addLayout(body, 1)

def _connect_canvas_interactions(window, vlay, theme):
    def _fit_3d_card_to_viewport():
        if (sc := getattr(window, "_canvas_scroll", None)) is None: return
        vh = sc.viewport().height()
        for key in ("temp", "pres", "vel", "layout", "3d", "pareto"):
            card = window._canvas_cards.get(key)
            if card is not None and card.isVisible() and vh > 24:
                height = vh - 18
                if key == "pareto":
                    stack = window.optimization.stack; page = stack.currentWidget()
                    stack.setMinimumHeight(max(page.minimumSizeHint().height(), page.heightForWidth(page.width())))
                    height = max(height, card.minimumSizeHint().height())
                elif key == "3d":
                    height = max(height, card.minimumSizeHint().height())
                window._canvas_default_h[key] = height
                card.setFixedHeight(int(height * getattr(window, "_canvas_zoom_factors", {}).get(key, 1.0)))

    window._fit_3d_card_to_viewport = _fit_3d_card_to_viewport
    window.optimization.fit_requested.connect(_fit_3d_card_to_viewport)
    window.optimization.result_tabs.currentChanged.connect(lambda _idx: refresh_field_controls(window))
    window.optimization.figures_changed.connect(lambda: refresh_field_controls(window))

    sc = window._canvas_scroll; orig_resize = sc.resizeEvent
    sc.resizeEvent = lambda ev, _o=orig_resize: (_o(ev) if _o else None, _fit_3d_card_to_viewport(), QTimer.singleShot(0, window, _fit_3d_card_to_viewport))
    for key in ("temp", "pres", "vel", "layout", "pareto", "3d"):
        if (card := window._canvas_cards.get(key)) is None: continue
        orig_show = card.showEvent
        def _card_show(ev, _o=orig_show, _is_3d=(key == "3d")):
            if _o is not None: _o(ev)
            if _is_3d: window._canvas_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            _fit_3d_card_to_viewport()
        card.showEvent = _card_show

    hl = window._hover_label = QLabel("")
    hl.setTextFormat(Qt.TextFormat.RichText); hl.setFixedHeight(20)
    hl.setStyleSheet(f"color: {theme['sub']}; font-size: 9pt; background: transparent; padding: 2px 12px;")
    vlay.addWidget(hl)
    for c in (window.canvas_temp, window.canvas_pres, window.canvas_vel):
        c.mpl_connect("motion_notify_event", window.workbench.on_hover)
        c.mpl_connect("button_press_event", window.workbench.on_canvas_click)

def build_canvas_area(window):
    from tm1.applications.gui.ui.widgets.field_factory import default_factory
    t, _t = default_factory().theme, get_theme()
    w = QWidget(); w.setStyleSheet(f"background: {_t['canvas']};")
    vlay = _box(QVBoxLayout, w, spacing=2)
    _build_canvas_toolbar(window, vlay, t, _t); _build_compute_progress(window, vlay, _t)
    _build_canvas_content(window, vlay, t); _connect_canvas_interactions(window, vlay, _t)
    return w

def _layout_split_cards(window, keys):
    lay, order = getattr(window, "_canvas_lay", None), getattr(window, "_canvas_card_order", None)
    if lay is None or order is None or not (keys := [k for k in (keys or ()) if k in window._canvas_cards][:2]): return
    for k in order:
        if (card := window._canvas_cards.get(k)) is not None: lay.removeWidget(card); card.hide()
    for i, k in enumerate(keys):
        if (card := window._canvas_cards.get(k)) is not None: lay.addWidget(card, 0, i); card.show()
    window.workbench.split_tabs = list(keys)

def _relayout_canvas_cards(window, cols):
    lay, order = getattr(window, "_canvas_lay", None), getattr(window, "_canvas_card_order", None)
    if lay is None or order is None: return
    cols = max(1, min(2, int(cols)))
    for key in order:
        if (card := window._canvas_cards.get(key)) is not None: lay.removeWidget(card)
    for i, key in enumerate(order):
        if (card := window._canvas_cards.get(key)) is not None: lay.addWidget(card, *divmod(i, cols))

def canvas_zoom_reset(window):
    if (panel := _active_3d_panel(window)) is not None:
        try: panel.fit_view(); return
        except Exception: pass
    tab = window.workbench.active_tab
    if (card := window._canvas_cards.get(tab)) and tab in window._canvas_default_h:
        getattr(window, "_canvas_zoom_factors", {}).pop(tab, None)
        card.setFixedHeight(window._canvas_default_h[tab])

def canvas_wheel_zoom(window, event, key):
    if not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
        window._canvas_scroll.wheelEvent(event); return
    if (delta := event.angleDelta().y()) == 0 or not (card := window._canvas_cards.get(key)): return
    factor = 1.1 if delta > 0 else 0.9
    factors = getattr(window, "_canvas_zoom_factors", {})
    factors[key] = factors.get(key, 1.0) * factor; window._canvas_zoom_factors = factors
    card.setFixedHeight(max(200, int(card.height() * factor)))
