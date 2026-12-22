from __future__ import annotations

import math

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from tm1.data_types.validator import kelvin_to_display, temp_text_to_kelvin

from tm1.applications.gui.ui.theme.fmt import claim_reasons, duration as fmt_duration, recorded_elapsed_s, warning_strip_summary
from tm1.applications.gui.ui.widgets.inspector_drawer import CollapsibleBand
from tm1.applications.gui.ui.widgets.nav_rail import _box, _clear_layout
from tm1.applications.gui.ui.widgets.readout_strip import ReadoutItem, ReadoutNotice
from tm1.applications.gui.ui.theme.symbols import SYM
from tm1.applications.gui.ui.theme.theme import RADIUS_BTN, flat_row_qss, get_theme, pill_btn_qss

def evaluate_result_status(result, summary: dict) -> tuple[str, str]:
    if result is None: return ("idle", "尚未计算")
    converged = summary.get("converged")
    if converged is False: return ("err", "未收敛")
    claims = summary["claims"]
    design = claims["design"]; gates = design["gates"]
    if (
        design["status"] == "rejected" or gates["applicability"] is False or gates["physical"] is False
        or claims["extrapolated"] or summary.get("envelope_valid") is False
        or bool(summary.get("warnings")) or bool(summary.get("extrap"))
    ):
        return ("warn", "完成 · 有提示")
    return ("ok", "已收敛") if converged is True else ("idle", "状态未知")

def _status_dot_icon(color_hex: str, size: int = 8) -> QIcon:
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr); pm.setDevicePixelRatio(float(dpr)); pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(QColor(color_hex))
    painter.drawEllipse(QPointF(size / 2.0, size / 2.0), size * 0.42, size * 0.42); painter.end()
    return QIcon(pm)

def _lbl(text: str, css: str, *, rich: bool = False, align=None, wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if rich or "<" in text: lab.setTextFormat(Qt.TextFormat.RichText)
    if align is not None: lab.setAlignment(align)
    if wrap: lab.setWordWrap(True)
    lab.setStyleSheet(css)
    return lab

def _kv_labels(label_text: str, theme: dict) -> tuple[QLabel, QLabel]:
    return (
        _lbl(label_text, f"color: {theme['sub']}; font-size: 9.5pt; font-weight: 400; background: transparent; border: none;"),
        _lbl("—", f"color: {theme['fg']}; font-family: {theme['mono_family']}; font-size: 9.5pt; font-weight: 600; background: transparent; border: none;", align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
    )

def _build_kv_row(parent_layout: QVBoxLayout, label_text: str, *, theme: dict) -> tuple[QLabel, QLabel]:
    row = QWidget(); row.setStyleSheet("background: transparent;")
    hl = _box(QHBoxLayout, row, (16, 6, 16, 6), 8)
    lbl, val = _kv_labels(label_text, theme)
    hl.addWidget(lbl); hl.addStretch(1); hl.addWidget(val); parent_layout.addWidget(row)
    return lbl, val

def _build_action_row(parent_layout: QVBoxLayout, label_text: str, callback, *, theme: dict) -> QPushButton:
    btn = QPushButton(label_text); btn.setFixedHeight(32); btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setStyleSheet(flat_row_qss(theme, extra=f"color: {theme['fg']}; padding: 0 16px; font-size: 9.5pt; font-weight: 400;", disabled=True))
    btn.clicked.connect(callback); parent_layout.addWidget(btn)
    return btn

def add_sample_point(window, x_mm: float, y_mm: float) -> bool:
    if not window.cache.has_any_results(): return False
    from tm1.applications.gui.ui.widgets.coord_inspector import _resolve_fields
    if not _resolve_fields(window, float(x_mm), float(y_mm)): return False
    points = getattr(window, "_probe_sample_points", None)
    if points is None: points = window._probe_sample_points = []
    points.append((float(x_mm), float(y_mm)))
    refresh_sample_points(window)
    return True

def clear_sample_points(window) -> None:
    window._probe_sample_points = []
    refresh_sample_points(window)

def refresh_sample_points(window) -> None:
    if (container := getattr(window, "_probe_points_layout", None)) is None: return
    _clear_layout(container)
    theme = get_theme()
    points: list[tuple[float, float]] = list(getattr(window, "_probe_sample_points", ()))
    if (band := getattr(window, "_result_readout_band", None)) is not None:
        band.header.set_title(f"读数 {len(points)}" if points else "读数")
    if not window.cache.has_any_results() or not points:
        container.addWidget(_lbl("点击二维结果场图添加定点三相读数", f"color: {theme['tert']}; font-size: 9pt; padding: 8px 16px; background: transparent; border: none;", wrap=True))
        return

    from tm1.applications.gui.ui.widgets.coord_inspector import _display_fields, _resolve_fields
    display_fields = _display_fields(window)
    for idx, (x_mm, y_mm) in enumerate(points, start=1):
        by_key = {k: (v, u) for k, v, u in _resolve_fields(window, x_mm, y_mm, fields=display_fields)}
        card_wrap = QWidget(); card_wrap.setStyleSheet("background: transparent;")
        cw = _box(QVBoxLayout, card_wrap, (16, 6, 16, 6), 4)
        head = _box(QHBoxLayout, spacing=6)
        head.addWidget(_lbl(f"#{idx}", f"color: {theme['fg']}; font-size: 9.5pt; font-weight: 600; background: transparent; border: none;"))
        head.addStretch(1)
        head.addWidget(_lbl(f"<i>x</i> {x_mm:.1f} · <i>y</i> {y_mm:.1f}\u202fmm", f"color: {theme['tert']}; font-family: {theme['mono_family']}; font-size: 8.5pt; background: transparent; border: none;", rich=True))
        cw.addLayout(head)

        box = QFrame(); box.setStyleSheet(f"QFrame {{ background: {theme['sunken']}; border: 1px solid {theme['border']}; border-radius: {RADIUS_BTN}px; }}")
        bl = _box(QHBoxLayout, box, (8, 6, 8, 6), 6)
        for key, sym_html in (("T_fA", SYM["T_fA"]), ("T_fB", SYM["T_fB"]), ("T_s", SYM["T_s"])):
            val, unit = by_key.get(key, ("—", ""))
            cell = QWidget(); cell.setStyleSheet("background: transparent; border: none;")
            cl = _box(QVBoxLayout, cell, (2, 0, 2, 0), 1)
            cl.addWidget(_lbl(sym_html, f"color: {theme['sub']}; font-size: 8.5pt; background: transparent; border: none;", rich=True))
            cl.addWidget(_lbl(f"{val}\u202f{unit}".strip() if val != "—" else "—", f"color: {theme['fg']}; font-family: {theme['mono_family']}; font-size: 9pt; font-weight: 600; background: transparent; border: none;"))
            bl.addWidget(cell, 1)
        cw.addWidget(box); container.addWidget(card_wrap)

def build_result_drawer_content(window) -> QWidget:
    theme = get_theme()
    body = QWidget(); body.setStyleSheet("background: transparent;")
    vlay = _box(QVBoxLayout, body)
    window._sb_labels, window._probe_sample_points = {}, []

    status_band = CollapsibleBand(
        "计算状态", first=True, collapsible=True, expanded=True,
        actions=[("日志", window.dialogs.show_solve_log), ("诊断", window.results.show_diag_dialog)],
    )
    for k, cap in (("status", "状态"), ("iters", "迭代 / 耗时")):
        _, window._sb_labels[k] = _build_kv_row(status_band.body_layout(), cap, theme=theme)
    vlay.addWidget(status_band)

    check_summary = window._lbl_check_summary = _lbl("—", f"color: {theme['tert']}; font-size: 11px; font-weight: 500; background: transparent;")
    check_band = CollapsibleBand("核查", collapsible=True, expanded=True, right_widget=check_summary)
    ck_body = check_band.body_layout()
    for k, cap in (("closure", "能量闭合"), ("envelope", "压缩性包络"), ("extrap", "适用范围")):
        _, window._sb_labels[k] = _build_kv_row(ck_body, cap, theme=theme)

    design_row = QWidget(); design_row.setStyleSheet("background: transparent;")
    design_col = _box(QVBoxLayout, design_row, (16, 6, 16, 6), 2)
    design_head = _box(QHBoxLayout, spacing=8)
    design_key, design_val = _kv_labels("设计资格", theme)
    design_head.addWidget(design_key); design_head.addStretch(1); design_head.addWidget(design_val)
    design_col.addLayout(design_head)
    design_reason = _lbl("", f"color: {theme['warn']}; font-size: 11px; font-weight: 400; background: transparent; padding: 0px;", wrap=True)
    design_reason.hide(); design_col.addWidget(design_reason); ck_body.addWidget(design_row)
    window._sb_labels["design"], window._sb_labels["design_reason"] = design_val, design_reason
    vlay.addWidget(check_band)

    readout_band = window._result_readout_band = CollapsibleBand("读数", collapsible=True, expanded=True, actions=[("清除", lambda: clear_sample_points(window))])
    rd_host = QWidget(); rd_host.setStyleSheet("background: transparent;")
    window._probe_points_layout = _box(QVBoxLayout, rd_host, (0, 2, 0, 6), 2)
    readout_band.body_layout().addWidget(rd_host); vlay.addWidget(readout_band)
    refresh_sample_points(window)

    canvas_band = CollapsibleBand("画布", collapsible=True, expanded=True)
    cv_body = canvas_band.body_layout(); cv_body.setContentsMargins(0, 4, 0, 6)
    _build_action_row(cv_body, "坐标探针  (Ctrl+I)", lambda: (fn := getattr(window, "_toggle_coord_inspector", None)) and fn(), theme=theme)
    window._btn_drawer_export_figure = _build_action_row(cv_body, "导出图像 — PNG / SVG / PDF", window.result_export.export_figure, theme=theme)
    window._btn_drawer_export_figure.setEnabled(False)
    window._btn_drawer_export_results = _build_action_row(cv_body, "导出完整结果 — CSV", window.result_export.export_results, theme=theme)
    window._btn_drawer_open_folder = _build_action_row(cv_body, "打开运行目录", lambda: window.dialogs.open_output_folder(scope="accepted_result"), theme=theme)
    window._btn_drawer_open_folder.setEnabled(False)
    vlay.addWidget(canvas_band); vlay.addStretch(1)
    window._result_drawer_content = body
    return body

def result_metric_texts(window) -> dict[str, str]:
    d = window.results.summary(); is_3d = d.get("mode") == "3d"
    def val(num, digits): return f"{num:.{digits}f}" if num is not None and math.isfinite(num) else "—"
    tA, tB = d.get("T_out_A_K"), d.get("T_out_B_K")
    return {
        "Q": val(d.get("Q_W"), 2 if is_3d else 1), "Q_unit": d.get("Q_unit", ""),
        "dP_A": val(d.get("dP_A"), 0 if is_3d else 1), "dP_B": val(d.get("dP_B"), 0 if is_3d else 1),
        "ToutA": val(None if tA is None else kelvin_to_display(tA, window._temp_unit), 2),
        "ToutB": val(None if tB is None else kelvin_to_display(tB, window._temp_unit), 2),
    }

def _values_equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool): return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return (math.isnan(a) and math.isnan(b)) or math.isclose(float(a), float(b), rel_tol=1e-7, abs_tol=1e-9)
    if isinstance(a, dict) and isinstance(b, dict): return a.keys() == b.keys() and all(_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)): return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    return a == b

def _compare_config_snapshots(window, saved_cfg: dict) -> bool:
    from tm1.applications.gui.ui.shell.window_config import config_from_window
    try:
        is_3d = window.combo_dim.currentIndex() == 1
        cur = config_from_window(window, strict=True, force_3d=is_3d).to_dict()
    except (ValueError, TypeError):
        return True
    if (
        bool(cur.get("is_3d")) != bool(saved_cfg.get("is_3d")) or cur.get("df_mode") != saved_cfg.get("df_mode")
        or (cur.get("extrap") or {}).get("allow") != (saved_cfg.get("extrap") or {}).get("allow")
        or any(not _values_equal(cur.get(k), saved_cfg.get(k)) for k in ("sco2_nu", "geometry", "solver", "zones"))
    ):
        return True
    for sec in ("bc_A", "bc_B"):
        c_bc, s_bc = dict(cur.get(sec) or {}), dict(saved_cfg.get(sec) or {})
        if is_3d: c_bc.pop("uniform_inlet_2d", None); s_bc.pop("uniform_inlet_2d", None)
        if not _values_equal(c_bc, s_bc): return True
    c_fl, s_fl = dict(cur.get("flags") or {}), dict(saved_cfg.get("flags") or {})
    c_fl.pop("temp_unit", None); s_fl.pop("temp_unit", None)
    if not _values_equal(c_fl, s_fl): return True
    for side in ("fluid_A", "fluid_B"):
        cf, sf = dict(cur.get(side) or {}), dict(saved_cfg.get(side) or {})
        if cf.get("mass_flow_kg_s") is not None and sf.get("mass_flow_kg_s") is not None:
            cf.pop("u_mps", None); sf.pop("u_mps", None)
        if not _values_equal(cf, sf): return True
    return False

def is_result_stale(window) -> bool:
    if (result := window.cache.get_result()) is None: return False
    prov = result.metadata.get("run_provenance")
    saved_preset = prov.get("preset") if isinstance(prov, dict) else None
    if not isinstance(saved_preset, dict):
        saved_cfg = (prov.get("config_snapshot") if isinstance(prov, dict) else None) or result.metadata.get("config_snapshot")
        return _compare_config_snapshots(window, saved_cfg) if isinstance(saved_cfg, dict) else False

    from tm1.applications.gui.ui.shell.window_config import LINE_EDITS, field_active, mass_flow_active
    is_3d = window.combo_dim.currentIndex() == 1
    for name, spec in LINE_EDITS.items():
        if field_active(window, spec, is_3d=is_3d) and (le := getattr(window, name, None)) is not None and le.property("inpError") == "true":
            return True
    cur = window.case_files.capture_current_preset("")
    cur_unit, sav_unit = cur.get("temp_unit", "K"), saved_preset.get("temp_unit", "K")
    cur_combos, sav_combos = cur.get("combos", {}), saved_preset.get("combos", {})
    if any((is_3d or k not in ("combo_inlet_modeA", "combo_inlet_modeB")) and cur_combos.get(k) != sav_combos.get(k) for k in window.case_files.PRESET_COMBOS):
        return True
    cur_checks, sav_checks = cur.get("checks", {}), saved_preset.get("checks", {})
    if any(cur_checks.get(k) != sav_checks.get(k) for k in window.case_files.PRESET_CHECKS): return True

    cur_edits, sav_edits = cur.get("line_edits", {}), saved_preset.get("line_edits", {})
    for name, spec in LINE_EDITS.items():
        if not field_active(window, spec, is_3d=is_3d) or (name == "le_uA" and mass_flow_active(window, "A")) or (name == "le_uB" and mass_flow_active(window, "B")):
            continue
        raw_c, raw_s = str(cur_edits.get(name, "")).strip(), str(sav_edits.get(name, "")).strip()
        if raw_c == raw_s and (name not in ("le_TinA", "le_TinB") or cur_unit == sav_unit): continue
        try:
            vc, vs = (
                (float(temp_text_to_kelvin(raw_c, cur_unit)), float(temp_text_to_kelvin(raw_s, sav_unit)))
                if name in ("le_TinA", "le_TinB") else (float(raw_c), float(raw_s))
            )
            if not math.isclose(vc, vs, rel_tol=1e-7, abs_tol=1e-9): return True
        except ValueError:
            return True
    if cur_checks.get("chk_zones") and not _values_equal(cur.get("zone_inputs"), saved_preset.get("zone_inputs")): return True
    if not _values_equal(cur.get("continuous_field"), saved_preset.get("continuous_field")): return True
    return not _values_equal(cur.get("sco2_nu_parameters") or {}, saved_preset.get("sco2_nu_parameters") or {})

def refresh_stale_indicator(window) -> None:
    if (strip := getattr(window, "readout_strip", None)) is not None and _active_shell_page(window) in ("run", "result"):
        strip.set_stale(is_result_stale(window))

def refresh_result_sidebar(window) -> None:
    labels, theme, values = getattr(window, "_sb_labels", None), get_theme(), result_metric_texts(window)
    result, d = window.cache.get_result(), window.results.summary()
    has_result = result is not None
    status_kind, status_text = evaluate_result_status(result, d)
    claims = d.get("claims")
    reasons = claim_reasons(claims) if claims is not None else []

    if labels:
        def _mark(key: str, text: str, ok):
            lbl = labels[key]; lbl.setText(text)
            color = {True: theme["ok"], False: theme["warn"], "err": theme["err"], None: theme["fg"]}[ok]
            lbl.setStyleSheet(f"color: {color}; background: transparent; border: none; font-family: {theme['mono_family']}; font-size: 9.5pt; font-weight: 600;")

        _mark("status", status_text, {"ok": True, "warn": False, "err": "err", "idle": None}[status_kind])
        if claims is not None:
            design = claims["design"]; gates = design["gates"]
            phys_ok, extrap_ok = gates["physical"], gates["applicability"]
            design_ok = {"eligible": True, "rejected": False}.get(design["status"])
            range_extrap = claims["extrapolated"]
        else:
            phys_ok = extrap_ok = design_ok = None; range_extrap = False

        rel = d.get("closure_rel")
        labels["closure"].setToolTip(d.get("closure_basis", "两侧焓流"))
        valid_rel = rel is not None and rel == rel
        _mark("closure", f"{abs(rel) * 100:.1f}\u202f%" if valid_rel else "—", phys_ok if valid_rel else None)
        env = d.get("envelope_valid")
        _mark("envelope", {True: "有效 ✓", False: "失效 ⚠"}.get(env, "—"), env)
        ex_warn = extrap_ok is True and range_extrap
        _mark("extrap", "裕度内外推 ⚠" if ex_warn else {True: "通过 ✓", False: "未通过 ⚠"}.get(extrap_ok, "未核实"), False if ex_warn else extrap_ok)
        _mark("design", {True: "通过 ✓", False: "未通过 ⚠"}.get(design_ok, "未核实"), design_ok)

        verdicts = [phys_ok, extrap_ok, design_ok] + ([env] if (d.get("mode") == "3d" or env is not None) else [])
        fails, unknowns = sum(v is False for v in verdicts), sum(v is None for v in verdicts)
        if (check_lbl := getattr(window, "_lbl_check_summary", None)) is not None:
            txt, col, wt = (
                ("—", theme["tert"], 500) if not has_result
                else (f"{fails} 项未通过", theme["warn"], 600) if fails > 0
                else ("部分未核实", theme["tert"], 500) if unknowns > 0
                else ("全部通过", theme["ok"], 600)
            )
            check_lbl.setText(txt); check_lbl.setStyleSheet(f"color: {col}; font-size: 11px; font-weight: {wt}; background: transparent;")

        labels["design"].setToolTip("\n".join(reasons))
        if (reason_lbl := labels.get("design_reason")) is not None:
            specific = [r.split("（实际 ")[0].strip() for r in reasons if r.strip() not in ("", "关联式适用范围未通过", "关联式适用范围未核实")]
            if not specific and design_ok is False and d.get("extrap"):
                specific = [str(d["extrap"][0]).split("（")[0].strip()]
            if specific:
                reason_lbl.setText(specific[0])
                reason_lbl.setStyleSheet(f"color: {theme['warn']}; font-size: 11px; font-weight: 400; background: transparent; padding: 0px;")
                reason_lbl.show()
            else:
                reason_lbl.clear(); reason_lbl.hide()
        it, ws = (d.get("iters") or {}).get("iter_outer"), recorded_elapsed_s(result)
        labels["iters"].setText(f"{it if it is not None else '—'} · {fmt_duration(ws) if isinstance(ws, (int, float)) else '—'}")

    export_label = "导出完整结果 — CSV + NPZ" if d.get("mode") == "3d" else "导出完整结果 — CSV"
    for attr in ("_btn_drawer_export_results", "_act_export_results"):
        if (w := getattr(window, attr, None)) is not None: w.setText(export_label); w.setEnabled(has_result)
    if (btn_folder := getattr(window, "_btn_drawer_open_folder", None)) is not None:
        btn_folder.setEnabled(window.dialogs.resolve_output_directory(scope="accepted_result") is not None)

    refresh_sample_points(window)
    if (strip := getattr(window, "readout_strip", None)) is not None:
        unit_t = "°C" if getattr(window, "_temp_unit", "K") == "C" else "K"
        items = [
            ReadoutItem(f"换热量 {SYM['Q']}", values["Q"], values["Q_unit"] or "W"),
            ReadoutItem(f"压降 {SYM['dP_A']}", values["dP_A"], "Pa"), ReadoutItem(f"压降 {SYM['dP_B']}", values["dP_B"], "Pa"),
            ReadoutItem(f"出口温度 {SYM['T_out_A']}", values["ToutA"], unit_t), ReadoutItem(f"出口温度 {SYM['T_out_B']}", values["ToutB"], unit_t),
        ]
        notice = None
        if has_result:
            extrap_list = d.get("extrap") or []
            if status_kind == "err": notice = ReadoutNotice("未收敛", "结果仅供参考，请核查诊断", kind="err")
            elif extrap_list:
                r0 = str(extrap_list[0]).split("（")[0].strip()
                if not any("\u4e00" <= ch <= "\u9fff" for ch in r0): r0 = warning_strip_summary(d)
                else:
                    if len(r0) > 36: r0 = r0[:35] + "…"
                    if len(extrap_list) > 1: r0 = f"{r0}（共 {len(extrap_list)} 项）"
                notice = ReadoutNotice("外推提示", r0, kind="warn")
            elif claims is not None and claims["extrapolated"] and not reasons:
                notice = ReadoutNotice("外推提示", warning_strip_summary(d), kind="warn")
            elif status_kind == "warn":
                notice = ReadoutNotice("运行提示", warning_strip_summary(d), kind="warn")
        window._single_run_readout_cache = (items, notice)
        if (page := _active_shell_page(window)) in ("run", "result"):
            strip.set_items(items); strip.set_notice(notice); strip.set_stale(is_result_stale(window))
            window._readout_owner_page = page
    refresh_header_status(window)

def _active_shell_page(window) -> str:
    if getattr(window, "page_stack", None) is not None and window.page_stack.currentWidget() is getattr(window, "quick_design", None):
        return "qd"
    tab = window.workbench.active_tab
    return "opt" if tab == "pareto" else ("result" if tab in ("temp", "pres", "vel", "3d") else "run")

def _style_status_pill(btn: QPushButton, kind: str, label: str, *, menu_arrow: bool = True) -> None:
    theme = get_theme()
    btn.setIcon(_status_dot_icon(theme[{"ok": "ok", "warn": "warn", "err": "err", "run": "accent_fg", "idle": "tert"}.get(kind, "tert")]))
    btn.setText(f"{label}  ▾" if menu_arrow else label)
    btn.setStyleSheet(pill_btn_qss(theme))

def refresh_header_status(window) -> None:
    page = _active_shell_page(window)
    if (btn := getattr(window, "btn_run_info", None)) is not None:
        result = window.cache.get_result()
        d = window.results.summary() if result is not None else {}
        elapsed = recorded_elapsed_s(result)
        dur = fmt_duration(elapsed) if isinstance(elapsed, (int, float)) else ""
        if not window.single_run.is_idle():
            kind, text = "run", "正在求解…"
        else:
            kind, _ = evaluate_result_status(result, d)
            prefix = "上次结果" if window.workbench.active_tab == "layout" else "完成"
            base = {"idle": "尚未计算" if result is None else "状态未知", "err": "未收敛", "warn": f"{prefix} · 有提示", "ok": prefix}.get(kind, "状态未知")
            text = f"{base} · {dur}" if (dur and kind in ("err", "warn", "ok")) else base
        _style_status_pill(btn, kind, text, menu_arrow=True)

    if (opt := getattr(window, "optimization", None)) is not None and hasattr(opt, "header_widgets"):
        opt_badge, opt_resume, opt_pause, opt_cancel, opt_start = opt.header_widgets()
        on_opt, opt_running = page == "opt", not opt.is_idle()
        _style_status_pill(opt_badge, *opt.status_badge_spec(), menu_arrow=True)
        opt_badge.setVisible(on_opt); opt_resume.setVisible(on_opt); opt_start.setVisible(on_opt and not opt_running)
        opt_pause.setVisible(on_opt and opt_running and opt.can_pause_active_job()); opt_cancel.setVisible(on_opt and opt_running)
        opt._result_pill.setVisible(on_opt and opt.shows_result_pill())
        if on_opt and hasattr(window, "btn_export"): window.btn_export.setVisible(opt.has_exportable_result())

    if (qd := getattr(window, "quick_design", None)) is not None and hasattr(qd, "header_widgets"):
        qd_badge, qd_export, qd_cancel, qd_run = qd.header_widgets()
        on_qd, qd_running = page == "qd", not qd.is_idle()
        _style_status_pill(qd_badge, *qd.status_badge_spec(), menu_arrow=False)
        qd_badge.setVisible(on_qd); qd_export.setVisible(on_qd); qd_run.setVisible(on_qd and not qd_running); qd_cancel.setVisible(on_qd and qd_running)

def update_result_sidebar_visibility(window) -> None:
    if (strip := getattr(window, "readout_strip", None)) is None: return
    page, focused = _active_shell_page(window), window.appearance.is_focused()
    toggle, has_result = getattr(window, "btn_result_summary", None), window.cache.has_any_results()
    if toggle is not None: toggle.setVisible(bool(page == "result" and has_result))
    if page in ("opt", "qd"):
        owner = getattr(window, "optimization" if page == "opt" else "quick_design", None)
        items, notice = owner.readout_spec() if owner is not None else ([], None)
        strip.set_items(items); strip.set_notice(notice); strip.set_stale(False)
        window._readout_owner_page = page; strip.setVisible(bool(items or notice) and not focused); return
    if getattr(window, "_readout_owner_page", "run") in ("opt", "qd"):
        if (cached := getattr(window, "_single_run_readout_cache", None)) is not None:
            strip.set_items(cached[0]); strip.set_notice(cached[1]); strip.set_stale(is_result_stale(window))
        window._readout_owner_page = page
    strip.setVisible(bool(has_result and (True if toggle is None else toggle.isChecked()) and not focused))
