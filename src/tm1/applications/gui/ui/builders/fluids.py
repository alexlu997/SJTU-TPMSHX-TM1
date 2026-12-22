from __future__ import annotations
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget
from tm1.applications.gui.ui.builders.domain import LABEL_COL_MIN_W, _add_band, _make_band_grid, _make_combo
from tm1.applications.gui.ui.theme.symbols import SYM
from tm1.applications.gui.ui.theme.theme import RADIUS_BTN, get_theme
from tm1.applications.gui.ui.shell.window_config import LINE_EDITS

_DIR_ITEMS = ["+x  左 → 右", "−x  右 → 左", "+y  下 → 上", "−y  上 → 下", "+z  前 → 后 (3D)", "−z  后 → 前 (3D)"]

def sync_direction_items(window, is_3d: bool) -> None:
    items = _DIR_ITEMS if is_3d else _DIR_ITEMS[:4]
    for side, fallback in (("A", 0), ("B", 3)):
        combo = getattr(window, f"combo_dir{side}", None)
        if combo is None or combo.count() == len(items): continue
        current = combo.currentIndex()
        next_idx = current if 0 <= current < len(items) else fallback
        with QSignalBlocker(combo):
            combo.clear(); combo.addItems(items); combo.setCurrentIndex(next_idx)
        if next_idx != current and hasattr(window, "_on_dir_changed"): window._on_dir_changed()

def refresh_fluid_model_visibility(window):
    window._ia_sections["sco2_nu"].setVisible(
        window.combo_fluidA.currentIndex() == 2 or window.combo_fluidB.currentIndex() == 2
        or window.combo_sco2_nu_mode.currentData() != "cfd_smooth"
    )
    window._co2_fixed_notice.setVisible(any(c.currentIndex() == 3 for c in (window.combo_fluidA, window.combo_fluidB)))

def refresh_inlet_mode(window, side):
    from tm1.applications.gui.ui.widgets.field_factory import _split_trailing_unit
    from tm1.applications.gui.ui.shell.window_config import mass_flow_active
    active = mass_flow_active(window, side)
    getattr(window, "le_u" + side).setReadOnly(active)
    getattr(window, "le_mass_flow" + side).setEnabled(active)
    label, _ = LINE_EDITS[f"le_u{side}"].editor_text("上次解析速度" if active else "入口速度", side)
    getattr(window, "_lbl_u" + side).setText(_split_trailing_unit(label)[0])
    window._kick_badge_timer()

def _box(layout_cls, margins=(0, 0, 0, 0), spacing=0, cls=QWidget, style="background: transparent;"):
    w = cls(); w.setStyleSheet(style)
    lay = layout_cls(w); lay.setContentsMargins(*margins); lay.setSpacing(spacing)
    return w, lay

def _build_pipe_section(window, lay, side, *, combo_style, dir_index):
    from tm1.applications.gui.ui.widgets.field_factory import default_factory
    f, theme = default_factory(), get_theme()
    gio, _ = _add_band(window, lay, f"pipe_{side.lower()}", f"端口 {side}")
    gio.setColumnStretch(1, 1); gio.setColumnStretch(2, 1)
    is_3d = hasattr(window, "combo_dim") and window.combo_dim.currentIndex() == 1
    combo = _make_combo(_DIR_ITEMS if is_3d else _DIR_ITEMS[:4], combo_style,
                        tooltip="入口速度在指定几何开口内均匀施加；开口外为壁面。", index=dir_index)
    combo.currentIndexChanged.connect(window._on_dir_changed)
    setattr(window, f"combo_dir{side}", combo)
    gio.addWidget(f.label("流动方向"), 0, 0); gio.addWidget(combo, 0, 1, 1, 2)
    hdr_css = f"color: {theme['tert']}; font-size: 11px; font-weight: 500; background: transparent; border: none;"
    for col, heading in ((1, "中心"), (2, "宽度")):
        h = QLabel(heading); h.setStyleSheet(hdr_css); gio.addWidget(h, 1, col)
    for row_offset, (end, key, title, is_3d_pair) in enumerate(
        (("in", "", "入口", False), ("in", "z_", "入口", True), ("out", "", "出口", False), ("out", "z_", "出口", True)), start=2
    ):
        row_lbl = f.label(f"{title} {'z' if is_3d_pair else 'x'}")
        gio.addWidget(row_lbl, row_offset, 0)
        for suffix in ("row", "ctr", "w"): setattr(window, f"_lbl_pipe{side}_{end}_{key}{suffix}", row_lbl)
        row_widgets = [row_lbl]
        for col, part in ((1, "ctr"), (2, "w")):
            spec = LINE_EDITS[f"le_pipe{side}_{end}_{key}{part}"]
            le = f.line_edit("" if spec.default is None else str(spec.default), unit="m")
            le.set_display_unit("mm", 1e3); gio.addWidget(le, row_offset, col)
            setattr(window, spec.widget, le); row_widgets.append(le)
        if is_3d_pair: window._3d_only_widgets += row_widgets

def _build_fluid_io_rows(window, g, side, t):
    from tm1.applications.gui.ui.widgets.field_factory import default_factory
    f, s = default_factory(), side
    mode = _make_combo([("速度 [m/s]", "velocity"), ("总质量流量 [kg/s]", "mass_flow")], t.style("COMBO"))
    setattr(window, f"combo_inlet_mode{s}", mode); f.add_row(g, 1, "入口输入", mode)
    window._3d_only_widgets += [g.itemAtPosition(1, 0).widget(), g.itemAtPosition(1, 1).widget()]
    for row, (key, title) in ((2, (f"le_u{s}", "入口速度")), (3, (f"le_mass_flow{s}", "总质量流量")),
                              (4, (f"le_Tin{s}", "入口温度")), (5, (f"le_Pin{s}", "入口绝压"))):
        spec = LINE_EDITS[key]; setattr(window, spec.widget, f.row(g, row, *spec.editor_text(title, s)))
    setattr(window, f"_lbl_u{s}", g.itemAtPosition(2, 0).widget())
    flow = getattr(window, f"le_mass_flow{s}")
    flow.setPlaceholderText("输入正数"); flow.setToolTip("按实际入口孔隙率和开口积分换算；计算或自动填充时更新速度。")
    window._3d_only_widgets += [flow, g.itemAtPosition(3, 0).widget()]
    mode.currentIndexChanged.connect(lambda: refresh_inlet_mode(window, side))
    refresh_inlet_mode(window, side)
    setattr(window, f"_lbl_Tin{s}_unit", g.itemAtPosition(4, 0).widget())
    getattr(window, f"le_Pin{s}").set_display_unit("kPa", 1e-3)
    gd, computed = _make_band_grid("物性预览", expanded=False)
    computed._set_expanded = computed.set_expanded
    setattr(window, f"_fluid_computed_{s}", computed)
    for row, (attr, lbl) in enumerate(((f"_v_rho{s}", f"{SYM['rho']} [kg/m³]"), (f"_v_Re{s}", SYM["Re"]),
                                       (f"_v_Nu{s}", SYM["Nu"]), (f"_v_dPL{s}", "d<i>P</i>/d<i>L</i> [Pa/m]"))):
        setattr(window, attr, f.res_row(gd, row, lbl))
    g.addWidget(computed, 6, 0, 1, 2)

def build_fluid_sections(window, lay):
    from tm1.applications.gui.ui.widgets.field_factory import default_factory
    f, theme = default_factory(), get_theme()
    t, combo_qss = f.theme, f.theme.style("COMBO")

    g_method, _ = _add_band(window, lay, "df_method", "Darcy–Forchheimer 求解方法")
    window.combo_df_mode = _make_combo(
        [("CFD 光滑壁面", "cfd_smooth"), ("实验标定", "experimental")], combo_qss,
        tooltip="内置上海预设默认使用实验标定。实验标定使用与具体实验 campaign、边界和压降定义绑定的有效修正；数据集选择不代表已证实的工质本征效应。",
    )
    f.add_row(g_method, 0, "方法", window.combo_df_mode)
    window._co2_fixed_notice = QLabel("CO₂：单相 HEOS；阻力 ×2.5、Nu ×1.28 为固定修正，独立于上方选择。两侧共用 CO₂ CFD 几何。")
    window._co2_fixed_notice.setWordWrap(True)
    window._co2_fixed_notice.setStyleSheet(f"color: {theme['sub']}; font-size: 9pt; background: transparent; border: none;")
    g_method.addWidget(window._co2_fixed_notice, 1, 0, 1, 2)

    g_nu, _ = _add_band(window, lay, "sco2_nu", "sCO₂ Nu 换热模型")
    window.combo_sco2_nu_mode = _make_combo(
        [("CFD 光滑壁面（默认）", "cfd_smooth"), ("有效系数标定", "experimental")], combo_qss,
        tooltip="独立于 D-F；选择现行有效系数，或导入带来源的参数。",
    )
    f.add_row(g_nu, 0, "方法", window.combo_sco2_nu_mode)
    for row, (attr, row_lbl, btn_txt, slot, tip) in enumerate((
        ("btn_sco2_nu_current", "现行参数", "使用现行有效系数", window.case_files.use_current_sco2_nu_parameters,
         "Gyroid 为换热量标定；Diamond 为同倍率迁移。适用范围见参数来源。"),
        ("btn_sco2_nu_parameters", "其他参数", "导入标定参数…", window.case_files.load_sco2_nu_parameters, ""),
    ), start=1):
        btn = QPushButton(btn_txt); btn.setStyleSheet(t.style("BTN_SECONDARY"))
        if tip: btn.setToolTip(tip)
        btn.clicked.connect(slot); setattr(window, attr, btn); f.add_row(g_nu, row, row_lbl, btn)
    window.lbl_sco2_nu_parameters = QLabel("未导入标定参数")
    window.lbl_sco2_nu_parameters.setStyleSheet(t.style("LBL")); window.lbl_sco2_nu_parameters.setWordWrap(True)
    f.add_row(g_nu, 3, "来源", window.lbl_sco2_nu_parameters)

    boundary_host, b_lay = _box(QVBoxLayout)
    seg_wrap, sw_lay = _box(QHBoxLayout, (16, 10, 16, 10))
    seg_frame, sf_lay = _box(QHBoxLayout, (2, 2, 2, 2), 2, QFrame,
                             f"QFrame {{ background: {theme['sunken']}; border: none; border-radius: {RADIUS_BTN}px; }}")
    seg_on = f"QPushButton {{ background: {theme['seg_on']}; color: {theme['fg']}; border: 1px solid {theme['border']}; border-radius: 5px; font-size: 12px; font-weight: 600; }}"
    seg_off = f"QPushButton {{ background: transparent; color: {theme['sub']}; border: none; border-radius: 5px; font-size: 12px; font-weight: 400; }}QPushButton:hover {{ color: {theme['fg']}; }}"
    side_stack = window._fluid_side_stack = QStackedWidget()
    side_stack.setStyleSheet("QStackedWidget { background: transparent; border: none; }")
    window._fluid_side_btns, window._fluid_side_pages = [], {}

    def select_fluid_side(idx: int) -> None:
        side_stack.setCurrentIndex(idx)
        for i, b in enumerate(window._fluid_side_btns):
            b.setChecked(i == idx); b.setStyleSheet(seg_on if i == idx else seg_off)

    window._select_fluid_side = select_fluid_side
    for idx, label in enumerate(("流体 A", "流体 B")):
        btn = QPushButton(label); btn.setCheckable(True); btn.setFixedHeight(26)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda _c=False, i=idx: select_fluid_side(i))
        sf_lay.addWidget(btn, 1); window._fluid_side_btns.append(btn)
    sw_lay.addWidget(seg_frame, 1); b_lay.addWidget(seg_wrap); b_lay.addWidget(side_stack, 1)

    for side, default_fluid, default_dir in (("A", 0, 0), ("B", 1, 3)):
        page, p_lay = _box(QVBoxLayout)
        g_fl, _ = _add_band(window, p_lay, f"fluid_{side.lower()}", f"流体 {side}",
                            actions=[("自动填充", getattr(window, f"auto_fill_fluid_{side.lower()}"))])
        combo = _make_combo(["Air", "Water", "sCO₂", "CO₂"], combo_qss,
                            tooltip=f"Fluid {side} supports Air, Water, sCO₂ and single-phase CO₂ (2D + 3D).", index=default_fluid)
        setattr(window, f"combo_fluid{side}", combo); f.add_row(g_fl, 0, "流体类型", combo)
        _build_fluid_io_rows(window, g_fl, side, t)
        _build_pipe_section(window, p_lay, side, combo_style=combo_qss, dir_index=default_dir)
        p_lay.addStretch(1); side_stack.addWidget(page); window._fluid_side_pages[side] = page

    select_fluid_side(0)
    window._fluids_row = window._ia_sections["fluids_row"] = boundary_host
    lay.addWidget(boundary_host)
    window.combo_df_mode.currentIndexChanged.connect(lambda: [getattr(window, f"_v_dPL{s}").setText("—") for s in "AB"])
    for combo in (window.combo_fluidA, window.combo_fluidB, window.combo_sco2_nu_mode):
        combo.currentIndexChanged.connect(lambda *_: refresh_fluid_model_visibility(window))
    refresh_fluid_model_visibility(window)
    try: window._on_dir_changed()
    except Exception: pass

__all__ = ["LABEL_COL_MIN_W", "sync_direction_items", "refresh_fluid_model_visibility", "refresh_inlet_mode", "build_fluid_sections"]
