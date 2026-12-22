from __future__ import annotations

from decimal import Decimal
from functools import partial
import math
import os
import re

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from tm1.applications.gui.controllers import ResultCache, SignalRouter
from tm1.applications.gui.controllers.worker_link import WorkerLink
from tm1.applications.gui.ui.panels.background_tasks import has_active_tasks
from tm1.applications.gui.ui.builders.fluids import refresh_fluid_model_visibility
from tm1.applications.gui.ui.builders.sidebar import refresh_stale_indicator
from tm1.applications.gui.ui.panels.case_files import CaseFiles
from tm1.applications.gui.ui.panels.compute_resources import bind_resource_controls
from tm1.applications.gui.ui.widgets.coord_inspector import install_coord_inspector
from tm1.applications.gui.ui.widgets.expr_eval import eval_expr, is_expression
from tm1.applications.gui.ui.widgets.field_factory import (
    FieldFactory,
    _format_decimal_exact,
    _scale_numeric_to_si_text,
    set_default_factory,
)
from tm1.applications.gui.ui.widgets.field_menu import install_field_menus
from tm1.applications.gui.ui.panels.field_results import FieldResults
from tm1.applications.gui.ui.panels.model_queries import model_fields, valid_model_form
from tm1.applications.gui.ui.plotting.plot_2d_results import redraw_result_fields
from tm1.applications.gui.ui.panels.result_export import ResultExport
from tm1.applications.gui.ui.shell.appearance import ShellAppearance
from tm1.applications.gui.ui.shell.dialogs import ShellDialogs
from tm1.applications.gui.ui.shell.shortcuts import ShellShortcuts
from tm1.applications.gui.ui.panels.single_run import SingleRun
from tm1.applications.gui.ui.theme.theme import apply_mpl_theme
from tm1.applications.gui.ui.theme.theme_manager import ThemeManager
from tm1.applications.gui.ui.builders.registry import build_ui, refresh_group_badges
from tm1.applications.gui.ui.shell.window_config import (
    LINE_EDITS,
    _parse_fluid_label,
    fluid_types_from_window,
    inlet_input_active,
    parse_field_decimal,
)
from tm1.applications.gui.ui.shell.workbench import Workbench
from tm1.applications.gui.ui.widgets.zone_editor import ZoneHandleManager
from tm1.data_types.compute_config import AIR_MAX_P_PA
from tm1.data_types.validator import convert_temp_decimal, format_unit_value, temp_text_to_kelvin
from tm1.model_configs.model_parameters import air_pressure_limit_error_zh

_NUM_UNIT_RE = re.compile(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-zμΜ°][A-Za-z0-9μΜ°/·()\s]*)\s*$")


def init_shell_subsystems(window, control) -> None:
    window.theme = ThemeManager(window)
    apply_mpl_theme()
    window.signals = SignalRouter(window)
    set_default_factory(FieldFactory(window.theme))
    window.cache = ResultCache(window)
    window.case_files = CaseFiles(window)
    window.results = FieldResults(window)
    window.result_export = ResultExport(window)
    window.worker_link = WorkerLink(window.case_files.store.base_dir, control)
    window.destroyed.connect(window.worker_link.shutdown)
    window.workbench = Workbench(window)
    window.single_run = SingleRun(window)
    window.worker_link.lost.connect(window.single_run.worker_lost)
    window.appearance = ShellAppearance(window)
    window.dialogs = ShellDialogs(window)
    window.shortcuts = ShellShortcuts(window)

    build_ui(window)
    bind_resource_controls(window)
    window.optimization.figures_changed.connect(window.result_export.refresh_export_button)
    apply_shell_accessibility(window)
    window._install_field_help()
    attach_field_validation(window)
    window._install_undo_stack()
    attach_stale_listeners(window)
    QTimer.singleShot(1200, window, window.dialogs.maybe_show_onboarding)
    window._apply_shanghai_defaults()
    window.case_files.restore_session()
    window.optimization.depth.setText(window.le_Lz.text())
    for le in (window.le_Nx, window.le_Ny, window.le_Nz):
        le.textEdited.connect(window._mark_grid_edited)
        window.signals.adopt(le.textEdited, window._mark_grid_edited, sender=le)
    window.shortcuts.setup()
    if os.environ.get("TPMSHX_PREINIT_3D", "0") == "1":
        window.workbench.schedule_3d_preinit()
    window._wire_fluid_defaults()
    window.dialogs.install_dialog_theme()
    install_coord_inspector(window)
    window._zone_handle_mgr = ZoneHandleManager(window)
    window._zone_handle_mgr.wire()
    install_field_menus(window)


def apply_shell_accessibility(window) -> None:
    window.optimization.start_button.setAccessibleName("Optimize")
    window.optimization.start_button.setAccessibleDescription(
        "Start multi-condition continuous-field search with the selected optimization method"
    )
    for attr, name, desc in (
        ("btn_compute", "Compute", "Run heat-transfer and pressure-drop solve for current parameters"),
        ("btn_more", "更多", "切换主题、温度单位和工作区，查看诊断、帮助与快捷键"),
        ("btn_collapse_parameters", "Parameter panel", "Collapse or expand the left parameter panel"),
        ("combo_tpms", "TPMS type", "Triply-Periodic Minimal Surface lattice type"),
        ("combo_dim", "Dimensionality", "Switch between 2D planar and 3D volumetric solve"),
        ("combo_fluidA", "Fluid A type", "Working fluid for channel A"),
        ("combo_fluidB", "Fluid B type", "Working fluid for channel B"),
        ("combo_dirA", "Flow direction A", "Principal flow axis for channel A"),
        ("combo_dirB", "Flow direction B", "Principal flow axis for channel B"),
        ("btn_tab_result", "Result tab", "Show available 2D or 3D results"),
        ("btn_tab_layout", "Layout tab", "Show zone layout preview"),
        ("btn_tab_pareto", "Pareto tab", "Show Pareto-front optimisation results"),
        ("progress", "Computation progress", "Current solve progress as a percentage"),
        ("zone_table", "Zone table", "Per-zone start, end, L, t parameters. Tab to navigate cells."),
        ("le_L", "Domain length", "Overall domain length in metres"),
        ("le_H", "Domain height", "Overall domain height in metres"),
        ("le_Lz", "Domain depth", "Domain extent in the z direction in metres"),
        ("le_Lcell", "TPMS cell size", "Unit-cell edge length in millimetres"),
        ("le_t", "Wall thickness", "TPMS solid wall thickness in millimetres"),
        ("le_ks", "Solid conductivity", "Thermal conductivity of the solid phase, W/m-K"),
        ("le_uA", "Fluid A velocity", "Interstitial velocity, m/s"),
        ("le_uB", "Fluid B velocity", "Interstitial velocity, m/s"),
        ("le_TinA", "Fluid A inlet temperature", "Inlet temperature of fluid A"),
        ("le_TinB", "Fluid B inlet temperature", "Inlet temperature of fluid B"),
        ("le_PinA", "Fluid A inlet pressure", "Absolute inlet pressure, Pa"),
        ("le_PinB", "Fluid B inlet pressure", "Absolute inlet pressure, Pa"),
        ("le_Nx", "Grid Nx", "Number of mesh cells in x direction"),
        ("le_Ny", "Grid Ny", "Number of mesh cells in y direction"),
        ("le_Nz", "Grid Nz", "Number of mesh cells in z direction"),
    ):
        if (w := getattr(window, attr, None)) is not None:
            try:
                w.setAccessibleName(name)
                w.setAccessibleDescription(desc)
            except Exception:
                pass


def attach_field_validation(window) -> None:
    window._field_validators = {}
    for attr, spec in LINE_EDITS.items():
        le = getattr(window, attr)
        cb = window._field_validators[attr] = make_field_handler(window, le, spec)
        le.editingFinished.connect(cb)
        window.signals.adopt(le.editingFinished, cb, sender=le)


def attach_stale_listeners(window) -> None:
    def _refresh(*_):
        window._form_revision += 1
        refresh_stale_indicator(window)

    for attr in LINE_EDITS:
        if (le := getattr(window, attr, None)) is not None:
            window.signals.connect(
                le.textChanged,
                partial(lambda n, _t: _refresh() if inlet_input_active(window, n) else None, attr),
                sender=le,
            )
    for names, sig_name in ((window.case_files.PRESET_COMBOS, "currentIndexChanged"), (window.case_files.PRESET_CHECKS, "toggled")):
        for name in names:
            if (obj := getattr(window, name, None)) is not None:
                sig = getattr(obj, sig_name)
                sig.connect(_refresh)
                window.signals.adopt(sig, _refresh, sender=obj)
    model = window.zone_table.model()
    for sig, sender in (
        (window._undo_stack.indexChanged, window._undo_stack),
        (window.zone_table.cellChanged, window.zone_table),
        (model.rowsRemoved, model),
        (model.rowsInserted, model),
    ):
        window.signals.connect(sig, _refresh, sender=sender)


def make_field_handler(window, le, spec):
    base_tip, attr, is_temp = le.toolTip() or "", spec.widget, spec.family == "temp"

    def _cb():
        if not inlet_input_active(window, attr):
            le.setProperty("inpError", "false")
            return
        getattr(window, "_kick_badge_timer", lambda: None)()
        scale, raw_txt = le.display_scale(), le.raw_display_text().strip()
        if not raw_txt:
            return

        unit_match, value, dec_val, parsed_text = _NUM_UNIT_RE.match(raw_txt), None, None, None
        if unit_match and (dec_val := parse_field_decimal(attr, unit_match[1], unit_match[2])) is not None:
            value = float(dec_val)
            if not is_temp:
                parsed_text = format_unit_value(value, "count") if spec.family == "count" else _format_decimal_exact(dec_val)
        if value is None:
            unit_match = None
            if is_expression(raw_txt) and (expr_val := eval_expr(raw_txt)) is not None:
                value = expr_val / scale
                if not is_temp:
                    parsed_text = (
                        format_unit_value(value, "count")
                        if spec.family == "count"
                        else (_scale_numeric_to_si_text(expr_val, scale) if math.isfinite(value) else repr(value))
                    )

        temp_unit = getattr(window, "_temp_unit", "K")
        formatted = parsed_text if parsed_text is not None else le.text().strip()
        reason = ""
        if spec.positive:
            try:
                v = (
                    float(formatted)
                    if not is_temp
                    else value
                    if unit_match
                    else float(convert_temp_decimal(Decimal(str(value)), temp_unit, "K"))
                    if value is not None
                    else float(temp_text_to_kelvin(formatted, temp_unit))
                )
                if not math.isfinite(v):
                    reason = "Must be finite"
                elif v <= 0:
                    reason, value = ("Must be above 0 K", None) if is_temp else ("Must be > 0", value)
                elif attr in ("le_PinA", "le_PinB") and v >= AIR_MAX_P_PA:
                    if _parse_fluid_label(getattr(window, f"combo_fluid{attr[-1]}", None)) == "air":
                        reason = air_pressure_limit_error_zh(attr[-1])
            except ValueError:
                reason = "Must be a number"

        if value is not None:
            if is_temp:
                if unit_match:
                    if temp_unit == "C":
                        dec_val = parse_field_decimal(attr, unit_match[1], unit_match[2], temp_unit="C")
                    formatted = _format_decimal_exact(dec_val)
                else:
                    formatted = _format_decimal_exact(Decimal(repr(value)))
            was = le.blockSignals(True)
            le.setText(formatted)
            le.blockSignals(was)
            if unit_match:
                unit = "°C" if is_temp and temp_unit == "C" else spec.unit
                window.dialogs.notify(f"已换算 {unit_match[1]} {unit_match[2]} → {formatted}（{unit}）", kind="info", duration_ms=4000)
            else:
                window.dialogs.notify(f"{attr}: {raw_txt} → {formatted}", kind="info", duration_ms=3500)

        new = "true" if reason else "false"
        if le.property("inpError") != new:
            le.setProperty("inpError", new)
            le.style().unpolish(le)
            le.style().polish(le)
        if reason:
            le.setToolTip(f"⚠ {reason}" + (f"\n{base_tip}" if base_tip else ""))
            window.dialogs.notify(f"⚠  Invalid input: {le.objectName() or 'field'} — {reason}", kind="warn", duration_ms=4000)
        else:
            le.setToolTip(base_tip)

    return _cb


def build_tpms_geometry_params(window) -> dict | None:
    try:
        params = model_fields(window)
        params["geometry_model"] = "co2" if "co2" in fluid_types_from_window(window).values() else "tpms"
        return params
    except ValueError as error:
        QMessageBox.critical(window, "几何输入错误", str(error))
        return None


def redraw_result_fields_safe(window) -> None:
    try:
        redraw_result_fields(window)
    except Exception:
        pass


__all__ = [
    "WorkerLink",
    "apply_shell_accessibility",
    "attach_field_validation",
    "attach_stale_listeners",
    "build_tpms_geometry_params",
    "has_active_tasks",
    "init_shell_subsystems",
    "make_field_handler",
    "redraw_result_fields_safe",
    "refresh_fluid_model_visibility",
    "refresh_group_badges",
    "valid_model_form",
]
