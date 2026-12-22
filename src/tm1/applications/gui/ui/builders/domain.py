from __future__ import annotations
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox, QWidget,
)
from tm1.applications.gui.ui.widgets.inspector_drawer import CollapsibleBand
from tm1.applications.gui.ui.theme.symbols import SYM
from tm1.applications.gui.ui.theme.theme import get_theme
from tm1.applications.gui.ui.shell.window_config import LINE_EDITS

LABEL_COL_MIN_W = 118

def _on_dim_changed(window):
    is_3d = window.combo_dim.currentIndex() == 1
    window.lbl_domain_shape.setText("长方体" if is_3d else "矩形")
    for w in getattr(window, "_3d_only_widgets", []): w.setVisible(is_3d)
    from tm1.applications.gui.ui.builders.fluids import refresh_inlet_mode, sync_direction_items
    sync_direction_items(window, is_3d)
    for side in "AB":
        if hasattr(window, "le_mass_flow" + side): refresh_inlet_mode(window, side)
    window.workbench.update_tab_visibility()
    if (getattr(window, "canvas_layout", None) is not None and window.isVisible()
            and window.workbench.active_tab == "layout" and window.page_stack.currentIndex() == 0):
        from tm1.applications.gui.ui.widgets.layout_drawer import draw_layout
        draw_layout(window, switch_tab=False)

def _make_band_grid(title: str, *, first: bool = False, expanded: bool = True, actions=()) -> tuple[QGridLayout, CollapsibleBand]:
    band = CollapsibleBand(title, first=first, collapsible=True, expanded=expanded, actions=actions)
    body = QWidget(); body.setStyleSheet("background: transparent;")
    grid = QGridLayout(body)
    grid.setContentsMargins(16, 10, 16, 12); grid.setVerticalSpacing(8); grid.setHorizontalSpacing(10)
    grid.setColumnMinimumWidth(0, LABEL_COL_MIN_W); grid.setColumnStretch(0, 0); grid.setColumnStretch(1, 1)
    band.set_body(body)
    return grid, band

def _add_band(window, lay, key: str, title: str, **kw) -> tuple[QGridLayout, CollapsibleBand]:
    grid, band = _make_band_grid(title, **kw)
    window._ia_sections[key] = band
    lay.addWidget(band)
    return grid, band

def _make_combo(items, style: str, *, tooltip: str = "", index: int | None = None) -> QComboBox:
    cb = QComboBox()
    for it in items: cb.addItem(*it) if isinstance(it, tuple) else cb.addItem(it)
    if index is not None: cb.setCurrentIndex(index if index < cb.count() else 0)
    cb.setStyleSheet(style)
    if tooltip: cb.setToolTip(tooltip)
    return cb

def build_domain_sections(window, lay):
    from tm1.applications.gui.ui.widgets.field_factory import default_factory
    f = default_factory()
    t, tc = f.theme, get_theme()
    combo_qss = t.style("COMBO")
    window._3d_only_widgets, window._ia_sections = [], {}

    g_dom, _ = _add_band(window, lay, "domain_geometry", "域几何", first=True)
    for row, (attr, title) in enumerate((("le_L", "长度"), ("le_H", "横向尺寸"), ("le_Lz", "厚度"))):
        setattr(window, attr, f.row(g_dom, row, *LINE_EDITS[attr].editor_text(title)))
    window._lbl_Lz = g_dom.itemAtPosition(2, 0).widget()
    window._3d_only_widgets += [window.le_Lz, window._lbl_Lz]
    window.lbl_domain_shape = QLabel("矩形")
    window.lbl_domain_shape.setStyleSheet(t.style("LBL"))
    window.lbl_domain_shape.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    f.add_row(g_dom, 3, "计算域形状", window.lbl_domain_shape)
    window.combo_dim = _make_combo(["2D", "3D"], combo_qss, tooltip="选择求解器的计算维度；结果中的场图 / 三维只切换显示方式。")
    window.combo_dim.currentIndexChanged.connect(lambda *_: _on_dim_changed(window))
    f.add_row(g_dom, 4, "计算维度", window.combo_dim)

    g_tpms, _ = _add_band(window, lay, "tpms_structure", "TPMS 结构", actions=[("计算几何", window.compute_tpms)])
    window.combo_tpms = _make_combo(["Diamond", "Gyroid"], combo_qss, index=1)
    f.add_row(g_tpms, 0, "拓扑类型", window.combo_tpms)
    for row, (attr, title) in enumerate((("le_Lcell", "胞元"), ("le_t", "壁厚"), ("le_ks", "热导率")), start=1):
        setattr(window, attr, f.row(g_tpms, row, *LINE_EDITS[attr].editor_text(title)))

    g_calc, _ = _add_band(window, lay, "tpms_computed", "几何计算值")
    for row, (attr, lbl) in enumerate((("_v_eps", SYM["eps"]), ("_v_A0", f"{SYM['A_0']} [m<sup>−1</sup>]"),
                                       ("_v_Dh", f"{SYM['D_h']} [mm]"), ("_v_Kss", f"{SYM['K_ss']} [W/(m·K)]"))):
        setattr(window, attr, f.res_row(g_calc, row, lbl))

    g_grid, _ = _add_band(window, lay, "grid_rect", "网格设置", first=True)
    for row, (attr, title) in enumerate((("le_Nx", "网格"), ("le_Ny", "网格"), ("le_Nz", "三维网格"))):
        setattr(window, attr, f.row(g_grid, row, *LINE_EDITS[attr].editor_text(title)))
    window._lbl_Nz = g_grid.itemAtPosition(2, 0).widget()
    window._3d_only_widgets += [window.le_Nz, window._lbl_Nz]
    window.combo_grid = _make_combo(
        [("常规网格", False), ("端口与壁面加密", True)], combo_qss,
        tooltip="端口与壁面加密在开口边缘和壁面集中布置网格，Nx/Ny/Nz 包含全部加密单元。\n上海水—空气预设使用端口加密；修改几何后需重新检查网格精度。",
    )
    f.add_row(g_grid, 3, "网格方案", window.combo_grid)

    g_policy, _ = _add_band(window, lay, "correlation_policy", "关联式适用范围")
    chk = window.chk_allow_extrap = QCheckBox("允许入口 Nu 超范围")
    chk.setChecked(True)
    chk.setToolTip("入口 Re 超出 Nu 关联式拟合范围时继续计算并告警，关闭则拒绝该入口工况。\n此选项不修正 Nu，不放宽 D-F 几何范围，也不保证芯体内所有局部状态都在验证域。")
    chk.setStyleSheet(
        f"QCheckBox {{ color: {tc['fg']}; font-size: 10pt; font-weight: 400; background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 4px 6px; spacing: 8px; }}"
        f"QCheckBox:hover {{ border-color: {tc['chk_hover_border']}; background: {tc['chk_hover_bg']}; }}QCheckBox:focus {{ outline: 0; border: 1px solid {tc['inp_focus']}; }}"
    )
    g_policy.addWidget(chk, 0, 0, 1, 2)

    g_cpu, sec_cpu = _add_band(window, lay, "compute_resources", "计算资源")
    cpu_card = window._cpu_card = QFrame(); cpu_card.setStyleSheet("QFrame { background: transparent; border: none; }")
    cpu_h = QHBoxLayout(cpu_card); cpu_h.setContentsMargins(0, 0, 0, 0); cpu_h.setSpacing(6)
    lbl_cores = QLabel("计算线程数")
    lbl_cores.setStyleSheet(f"QLabel {{ color: {tc['sub']}; font-size: 10pt; font-weight: 400; background: transparent; border: none; padding: 0; }}")
    spin = window.spin_cpu_cores = QSpinBox()
    spin.setAlignment(Qt.AlignmentFlag.AlignCenter); spin.setFixedWidth(72); spin.setMinimumHeight(26)
    spin.setStyleSheet(
        f"QSpinBox {{ background: {tc['inp_bg']}; color: {tc['inp_fg']}; border: 1px solid {tc['inp_border']}; border-radius: 5px; padding: 2px 4px; }}"
        f"QSpinBox:focus {{ border-color: {tc['inp_focus']}; }}QSpinBox::up-button, QSpinBox::down-button {{ width: 0; height: 0; border: none; }}"
    )
    step_qss = (
        f"QPushButton {{ background: {tc['popover']}; color: {tc['fg']}; border: 1px solid {tc['border_strong']}; border-radius: 5px; font-size: 11pt; font-weight: 600; padding: 0; }}"
        f"QPushButton:hover {{ border-color: {tc['accent']}; background: {tc['hover']}; }}QPushButton:pressed {{ background: {tc['sunken']}; }}"
    )
    btns = []
    for text, fn, tip in (("−", spin.stepDown, "减少线程数"), ("+", spin.stepUp, "增加线程数")):
        b = QPushButton(text); b.setFixedSize(26, 26); b.setStyleSheet(step_qss)
        b.setToolTip(tip); b.setFocusPolicy(Qt.FocusPolicy.NoFocus); b.clicked.connect(fn); btns.append(b)
    cpu_h.addWidget(lbl_cores); cpu_h.addStretch(1); cpu_h.addWidget(btns[0]); cpu_h.addWidget(spin); cpu_h.addWidget(btns[1])
    g_cpu.addWidget(cpu_card, 0, 0, 1, 2)
    window._3d_only_widgets.append(sec_cpu)
    _on_dim_changed(window)
