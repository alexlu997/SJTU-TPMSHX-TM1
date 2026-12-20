from decimal import Decimal
from functools import partial
import math
import os
from pathlib import Path
import re

import matplotlib
matplotlib.use("QtAgg")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox, QWidget

from tm1.applications.gui.controllers.worker_link import WorkerLink
from tm1.applications.gui.ui.case_files import CaseFiles, shanghai_field_defaults
from tm1.applications.gui.ui.field_results import FieldResults
from tm1.applications.gui.ui.mixins import FluidInputMixin, UIBuilderMixin, ZonePanelMixin
from tm1.applications.gui.ui.result_export import ResultExport
from tm1.applications.gui.ui.shell_appearance import ShellAppearance
from tm1.applications.gui.ui.shell_dialogs import ShellDialogs
from tm1.applications.gui.ui.shell_shortcuts import ShellShortcuts
from tm1.applications.gui.ui.single_run import SingleRun
from tm1.applications.gui.ui.ui_constants import TOAST_MS_MED
from tm1.applications.gui.ui.window_config import LINE_EDITS, parse_field_decimal
from tm1.applications.gui.ui.workbench import Workbench
from tm1.data_types.compute_config import AIR_MAX_P_PA, SCO2_P_RANGE_PA
from tm1.data_types.validator import convert_temp_decimal, format_unit_value, temp_text_to_kelvin
from tm1.model_configs.df_domain import TRAIN_L, TRAIN_T
from tm1.run_control.module_ports import RunControl

_NUM_UNIT_RE = re.compile(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-zμΜ°][A-Za-z0-9μΜ°/·()\s]*)\s*$")

class Main_Menu(ZonePanelMixin, UIBuilderMixin, FluidInputMixin, QMainWindow):
    _DIR_MAP = {0: "+x", 1: "-x", 2: "+y", 3: "-y", 4: "+z", 5: "-z"}
    _FLUID_DEFAULTS = {
        "Air": {"u": 20.0, "T": 422.0, "P": 101325.0}, "Water": {"u": 0.15, "T": 300.0, "P": 101325.0},
        "sCO₂": {"u": 2.0, "T": 350.0, "P": 12000000.0}, "CO₂": {"u": 0.3, "T": 340.0, "P": 8000000.0},
    }
    _AIR_PRESSURE_HELP = f"<br/>理想气体空气入口绝对压力须 &lt; {AIR_MAX_P_PA / 1e6:g} MPa。"
    _CO2_PRESSURE_HELP = (
        f"<br/>For sCO₂, the entire actual local pressure field must remain within {SCO2_P_RANGE_PA[0] / 1e6:g}–{SCO2_P_RANGE_PA[1] / 1e6:g} MPa. "
        "Check the whole field. Allow for the computed pressure variation."
    )
    _FIELD_HELP = {
        "le_L": "<b>Domain length <i>L</i><sub>x</sub></b> [m]<br/>Flow-direction extent of the TPMS heat-exchanger block. Excludes any external piping.",
        "le_H": "<b>Domain width <i>H</i></b> [m]<br/>Cross-flow extent.",
        "le_Lz": "<b>Domain depth <i>L<sub>z</sub></i></b> [m] (3D only)<br/>Out-of-plane extent. 2D runs treat Lz as unit depth.",
        "le_Lcell": f"<b>TPMS unit-cell edge <i>L</i></b> [mm]<br/>Fixed CFD grid from {TRAIN_L[0]:g} to {TRAIN_L[1]:g} mm. Intermediate values use interpolation. Drives D<sub>h</sub>, porosity and permeability.",
        "le_t": f"<b>TPMS wall thickness <i>t</i></b> [mm]<br/>Fixed CFD grid from {TRAIN_T[0]:g} to {TRAIN_T[1]:g} mm. Intermediate values use interpolation.",
        "le_ks": "<b>Solid thermal conductivity <i>k<sub>s</sub></i></b> [W/(m·K)]<br/>SS316L ≈ 16, Inconel 625 ≈ 12, copper ≈ 390.",
        "le_uA": "<b>Fluid A interstitial velocity <i>u<sub>A</sub></i></b> [m/s]<br/>孔隙内速度 = 表观速度 / ε<sub>f</sub>。Nu 的 Re 适用范围随流体类型变化，自动填充会显示对应范围提示。",
        "le_uB": "<b>Fluid B interstitial velocity <i>u<sub>B</sub></i></b> [m/s]<br/>孔隙内速度 = 表观速度 / ε<sub>f</sub>。Nu 的 Re 适用范围随流体类型变化，自动填充会显示对应范围提示。",
        "le_TinA": "<b>Fluid A inlet temperature <i>T<sub>in,A</sub></i></b><br/>内部计算使用 K；可在“更多”菜单中切换 K/°C 显示。",
        "le_TinB": "<b>Fluid B inlet temperature <i>T<sub>in,B</sub></i></b><br/>内部计算使用 K；可在“更多”菜单中切换 K/°C 显示。",
        "le_PinA": "<b>Fluid A inlet absolute pressure <i>P<sub>in,A</sub></i></b> [Pa]<br/>101 325 = 1 atm. Gauge + atm." + _AIR_PRESSURE_HELP + _CO2_PRESSURE_HELP,
        "le_PinB": "<b>Fluid B inlet absolute pressure <i>P<sub>in,B</sub></i></b> [Pa]" + _AIR_PRESSURE_HELP + _CO2_PRESSURE_HELP,
        "le_Nx": "<b>Grid count along <i>x</i></b><br/>端口与壁面加密方案中，输入格数包含全部加密单元；实际网格及端口覆盖情况见计算前的网格检查。",
        "le_Ny": "<b>Grid count along <i>y</i></b><br/>端口与壁面加密方案中，输入格数包含全部加密单元；实际网格及端口覆盖情况见计算前的网格检查。",
        "le_Nz": "<b>Grid count along <i>z</i></b> (3D only)<br/>端口与壁面加密方案中，输入格数包含全部加密单元；内部开口边缘会分段，每段均需足够单元，具体要求见网格检查。",
    }
    _MAX_RECENT_RUNS = 5

    def __init__(self, *, control=RunControl()):
        super().__init__()
        self.run_control = control
        self.setCentralWidget(QWidget()); self.setWindowTitle("SJTU-TPMSHX")
        self.resize(1440, 900); self.setMinimumSize(900, 720)
        if (icon_path := Path(__file__).resolve().parents[3] / "assets" / "logos" / "sjtulogosilver.png").exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        self._temp_unit, self._form_revision, self._sco2_nu_parameters, self._close_pending, self._continuous_field_spec = "K", 0, {}, False, None

        from tm1.applications.gui.controllers import ResultCache, SignalRouter
        from tm1.applications.gui.ui.compute_resources import bind_resource_controls
        from tm1.applications.gui.ui.coord_inspector import install_coord_inspector
        from tm1.applications.gui.ui.field_factory import FieldFactory, set_default_factory
        from tm1.applications.gui.ui.field_menu import install_field_menus
        from tm1.applications.gui.ui.theme import apply_mpl_theme
        from tm1.applications.gui.ui.theme_manager import ThemeManager
        from tm1.applications.gui.ui.ui_builders import build_ui
        from tm1.applications.gui.ui.zone_editor import ZoneHandleManager

        self.theme = ThemeManager(self); apply_mpl_theme(); self.signals = SignalRouter(self)
        set_default_factory(FieldFactory(self.theme))
        self.cache, self.case_files, self.results, self.result_export = ResultCache(self), CaseFiles(self), FieldResults(self), ResultExport(self)
        self.worker_link = WorkerLink(self.case_files.store.base_dir, control)
        self.destroyed.connect(self.worker_link.shutdown)
        self.workbench, self.single_run = Workbench(self), SingleRun(self)
        self.worker_link.lost.connect(self.single_run.worker_lost)
        self.appearance, self.dialogs, self.shortcuts = ShellAppearance(self), ShellDialogs(self), ShellShortcuts(self)

        build_ui(self); bind_resource_controls(self)
        self.optimization.figures_changed.connect(self.result_export.refresh_export_button)
        self._apply_accessibility(); self._install_field_help(); self._attach_field_validation()
        self._install_undo_stack(); self._attach_stale_listeners()
        QTimer.singleShot(1200, self, self.dialogs.maybe_show_onboarding)
        self._apply_shanghai_defaults(); self.case_files.restore_session()
        self.optimization.depth.setText(self.le_Lz.text())
        for le in (self.le_Nx, self.le_Ny, self.le_Nz):
            le.textEdited.connect(self._mark_grid_edited); self.signals.adopt(le.textEdited, self._mark_grid_edited, sender=le)
        self.shortcuts.setup()
        if os.environ.get("TPMSHX_PREINIT_3D", "0") == "1": self.workbench.schedule_3d_preinit()
        self._wire_fluid_defaults(); self.dialogs.install_dialog_theme(); install_coord_inspector(self)
        self._zone_handle_mgr = ZoneHandleManager(self); self._zone_handle_mgr.wire(); install_field_menus(self)
        self.setAcceptDrops(True); QTimer.singleShot(0, self, self._preview_initial_geometry)

    def showEvent(self, event):
        super().showEvent(event); self.worker_link.start(); self.appearance.schedule_initial_reveal(); self.appearance.sync_viewport_layout()
    def resizeEvent(self, event): super().resizeEvent(event); self.appearance.sync_viewport_layout()
    def dragMoveEvent(self, event): self.dragEnterEvent(event)
    def _mark_grid_edited(self, _txt=None): self._user_edited_grid = True

    def dragEnterEvent(self, event):
        mime = event.mimeData()
        event.acceptProposedAction() if (mime.hasUrls() and any(u.toLocalFile().lower().endswith(".json") for u in mime.urls())) else event.ignore()

    def dropEvent(self, event):
        mime = event.mimeData()
        paths = [u.toLocalFile() for u in mime.urls() if u.toLocalFile().lower().endswith(".json")] if mime.hasUrls() else []
        event.acceptProposedAction() if (paths and self.case_files.load_config_path(paths[0])) else event.ignore()

    def _reset_defaults(self):
        self._user_edited_grid = False; self.case_files.invalidate_results_for_preset_load(); self._apply_shanghai_defaults()
        self.dialogs.notify("已重置为默认算例参数。", kind="info", duration_ms=TOAST_MS_MED)

    def _apply_shanghai_defaults(self):
        self._form_revision += 1; self.case_files.active_preset_name = "Shanghai (3D Gyroid)"
        self.case_files.set_shanghai_grid(is_3d=True)
        self.combo_df_mode.setCurrentIndex(self.combo_df_mode.findData("experimental"))
        for attr, val in shanghai_field_defaults(is_3d=True).items():
            if (w := getattr(self, attr, None)) is None: continue
            try: self._set_temp_K(w, val) if (attr in ("le_TinA", "le_TinB") and val != "") else w.setText(val)
            except Exception: pass
        for attr, idx in (("combo_tpms", 1), ("combo_dim", 1), ("combo_dirA", 0), ("combo_dirB", 3), ("combo_fluidA", 0), ("combo_fluidB", 1), ("combo_inlet_modeA", 1), ("combo_inlet_modeB", 1)):
            try:
                if (c := getattr(self, attr, None)) is not None and 0 <= idx < c.count():
                    if attr in ("combo_fluidA", "combo_fluidB"): blocked = c.blockSignals(True); c.setCurrentIndex(idx); c.blockSignals(blocked)
                    else: c.setCurrentIndex(idx)
            except Exception: pass
        self.combo_sco2_nu_mode.setCurrentIndex(self.combo_sco2_nu_mode.findData("cfd_smooth"))
        self.case_files.set_sco2_nu_parameters({})
        self.chk_allow_extrap.setChecked(True); self.chk_zones.setChecked(False); self.combo_zone_axis.setCurrentIndex(0)
        self._grid_nx = 2; self._zone_init_1d(3)
        self._pareto_x_decision = None; self._pareto_y_trans_inlet = self._pareto_y_trans_outlet = 0.2
        self.optimization.use_current_condition(); self._user_edited_grid = True
        self._refresh_field_validation(); self.case_files.resync_undo_baseline()
        from tm1.applications.gui.ui.builders_fluids import refresh_fluid_model_visibility
        refresh_fluid_model_visibility(self)

    def _form_query(self, method, params, apply, *, title="输入错误", on_error=None):
        from shiboken6 import isValid
        if method in ("model.tpms_geometry", "model.tpms_point"):
            from tm1.applications.gui.ui.model_queries import valid_model_form
            if not valid_model_form(self, method, params, title): return
        revision = self._form_revision
        def current(): return isValid(self) and not self._close_pending and self._form_revision == revision
        self.worker_link.call(
            method, params,
            lambda res: apply(res) if current() else None,
            lambda err: (QMessageBox.critical(self, title, err["message"]) if on_error is None else on_error(err)) if current() else None,
        )

    def compute_tpms(self, *, on_ready=None):
        from tm1.applications.gui.ui.model_queries import model_fields
        from tm1.applications.gui.ui.window_config import fluid_types_from_window
        try:
            params = model_fields(self)
            params["geometry_model"] = "co2" if "co2" in fluid_types_from_window(self).values() else "tpms"
        except ValueError as error:
            QMessageBox.critical(self, "几何输入错误", str(error)); return

        def geometry(result):
            eps, area, dh = result["porosity_frac"], result["a_s_1_m"], result["D_h_m"]
            self._v_eps.setText(f"{eps:.5f}"); self._v_A0.setText(f"{area:.2f}")
            self._v_Dh.setText(f"{dh * 1000:.4f}"); self._v_Kss.setText(f"{result['K_ss_W_mK']:.5f}")
            self.dialogs.notify(f"TPMS 几何：ε={eps:.4f}  A₀={area:.1f}  D_h={dh * 1000:.3f} mm", kind="info", duration_ms=5000)
            if self._user_edited_grid:
                if on_ready: on_ready()
                return
            dim = 3 if self.combo_dim.currentIndex() == 1 else 2
            try:
                grid = dict(dimension=dim, L_dom_m=float(self.le_L.text()), H_dom_m=float(self.le_H.text()), D_h_m=dh)
                if dim == 3:
                    try: grid["Lz_m"] = float(self.le_Lz.text())
                    except ValueError: grid["Lz_m"] = 0.02
                    grid["port_wall_refine"] = bool(self.combo_grid.currentData())
                    grid["ports"] = [{(k if k == "dir" else k + "_m"): v for k, v in self._fluid_config(s).items()} for s in "AB"]
                else:
                    grid["alpha"] = 0.4
            except ValueError:
                if on_ready: on_ready()
                return
            def apply_grid(counts):
                if not self._user_edited_grid:
                    for key in ("Nx", "Ny", "Nz")[:dim]: getattr(self, "le_" + key).setText(str(counts[key]))
                if on_ready: on_ready()
            self._form_query("model.suggest_grid", grid, apply_grid)
        self._form_query("model.tpms_geometry", params, geometry, title="几何输入错误")

    def _redraw_temp_if_ready(self):
        try:
            from tm1.applications.gui.ui.plot_2d_results import redraw_result_fields
            redraw_result_fields(self)
        except Exception: pass

    def closeEvent(self, event):
        if self.worker_link.closing: super().closeEvent(event); return
        if not self._close_pending:
            try: saved = bool(self.case_files.save_session())
            except Exception: saved = False
            if not saved and QMessageBox.warning(
                self, "会话未保存", "当前输入保存失败。取消关闭可继续编辑或另存配置；放弃将关闭软件，未保存的输入会丢失。",
                QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Discard, QMessageBox.StandardButton.Cancel,
            ) != QMessageBox.StandardButton.Discard:
                event.ignore(); return
        from tm1.applications.gui.ui.background_tasks import has_active_tasks
        if has_active_tasks(self):
            event.ignore()
            if not self._close_pending:
                self._close_pending = True
                for page in (self.single_run, self.optimization, self.quick_design): page.cancel()
            self.setEnabled(False); self.dialogs.notify("正在关闭 — 等待当前任务安全结束…", kind="info", duration_ms=5000)
            if not hasattr(self, "_close_retry_timer"):
                self._close_retry_timer = QTimer(self); self._close_retry_timer.timeout.connect(self.close); self._close_retry_timer.start(100)
            return
        self._close_pending = True
        if hasattr(self, "_close_retry_timer"): self._close_retry_timer.stop()
        app = QApplication.instance()
        if self.isVisible() and self.testAttribute(Qt.WidgetAttribute.WA_QuitOnClose) and self.worker_link.active and app.quitOnLastWindowClosed():
            app.setQuitOnLastWindowClosed(False)
            def quit_after_last_window():
                for link in app.findChildren(WorkerLink):
                    if link.closing and link.active: link.stopped.connect(quit_after_last_window); return
                app.setQuitOnLastWindowClosed(True)
                if not any(w.isVisible() and w.testAttribute(Qt.WidgetAttribute.WA_QuitOnClose) for w in app.topLevelWidgets()): app.quit()
            self.worker_link.stopped.connect(quit_after_last_window)
        self.worker_link.shutdown(); self.workbench.close_views(); self.signals.disconnect_all()
        super().closeEvent(event)

    def _apply_accessibility(self):
        self.optimization.start_button.setAccessibleName("Optimize")
        self.optimization.start_button.setAccessibleDescription("Start multi-condition continuous-field search with the selected optimization method")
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
            if (w := getattr(self, attr, None)) is not None:
                try: w.setAccessibleName(name); w.setAccessibleDescription(desc)
                except Exception: pass

    def _attach_field_validation(self):
        self._field_validators = {}
        for attr, spec in LINE_EDITS.items():
            le = getattr(self, attr); cb = self._field_validators[attr] = self._make_field_handler(le, spec)
            le.editingFinished.connect(cb); self.signals.adopt(le.editingFinished, cb, sender=le)

    def _attach_stale_listeners(self):
        from tm1.applications.gui.ui.builders_sidebar import refresh_stale_indicator
        from tm1.applications.gui.ui.window_config import inlet_input_active
        def _refresh(*_): self._form_revision += 1; refresh_stale_indicator(self)
        for attr in LINE_EDITS:
            if (le := getattr(self, attr, None)) is not None:
                self.signals.connect(le.textChanged, partial(lambda n, _t: _refresh() if inlet_input_active(self, n) else None, attr), sender=le)
        for names, sig_name in ((self.case_files.PRESET_COMBOS, "currentIndexChanged"), (self.case_files.PRESET_CHECKS, "toggled")):
            for name in names:
                if (obj := getattr(self, name, None)) is not None:
                    sig = getattr(obj, sig_name); sig.connect(_refresh); self.signals.adopt(sig, _refresh, sender=obj)
        model = self.zone_table.model()
        for sig, sender in ((self._undo_stack.indexChanged, self._undo_stack), (self.zone_table.cellChanged, self.zone_table), (model.rowsRemoved, model), (model.rowsInserted, model)):
            self.signals.connect(sig, _refresh, sender=sender)

    def _refresh_field_validation(self):
        for cb in self._field_validators.values(): cb()

    def _make_field_handler(self, le, spec):
        base_tip, attr, is_temp = le.toolTip() or "", spec.widget, spec.family == "temp"
        def _cb():
            from tm1.applications.gui.ui.expr_eval import eval_expr, is_expression
            from tm1.applications.gui.ui.field_factory import _format_decimal_exact, _scale_numeric_to_si_text
            from tm1.applications.gui.ui.window_config import inlet_input_active
            if not inlet_input_active(self, attr): le.setProperty("inpError", "false"); return
            getattr(self, "_kick_badge_timer", lambda: None)()
            scale, raw_txt = le.display_scale(), le.raw_display_text().strip()
            if not raw_txt: return

            unit_match, value, dec_val, parsed_text = _NUM_UNIT_RE.match(raw_txt), None, None, None
            if unit_match and (dec_val := parse_field_decimal(attr, unit_match[1], unit_match[2])) is not None:
                value = float(dec_val)
                if not is_temp: parsed_text = format_unit_value(value, "count") if spec.family == "count" else _format_decimal_exact(dec_val)
            if value is None:
                unit_match = None
                if is_expression(raw_txt) and (expr_val := eval_expr(raw_txt)) is not None:
                    value = expr_val / scale
                    if not is_temp:
                        parsed_text = format_unit_value(value, "count") if spec.family == "count" else (_scale_numeric_to_si_text(expr_val, scale) if math.isfinite(value) else repr(value))

            temp_unit, formatted, reason = getattr(self, "_temp_unit", "K"), parsed_text if parsed_text is not None else le.text().strip(), ""
            if spec.positive:
                try:
                    v = (
                        float(formatted) if not is_temp else value if unit_match
                        else float(convert_temp_decimal(Decimal(str(value)), temp_unit, "K")) if value is not None
                        else float(temp_text_to_kelvin(formatted, temp_unit))
                    )
                    if not math.isfinite(v): reason = "Must be finite"
                    elif v <= 0: reason, value = ("Must be above 0 K", None) if is_temp else ("Must be > 0", value)
                    elif attr in ("le_PinA", "le_PinB") and v >= AIR_MAX_P_PA:
                        from tm1.applications.gui.ui.window_config import _parse_fluid_label
                        from tm1.model_configs.model_parameters import air_pressure_limit_error_zh
                        if _parse_fluid_label(getattr(self, f"combo_fluid{attr[-1]}", None)) == "air": reason = air_pressure_limit_error_zh(attr[-1])
                except ValueError:
                    reason = "Must be a number"

            if value is not None:
                if is_temp:
                    if unit_match:
                        if temp_unit == "C": dec_val = parse_field_decimal(attr, unit_match[1], unit_match[2], temp_unit="C")
                        formatted = _format_decimal_exact(dec_val)
                    else:
                        formatted = _format_decimal_exact(Decimal(repr(value)))
                was = le.blockSignals(True); le.setText(formatted); le.blockSignals(was)
                if unit_match:
                    unit = "°C" if is_temp and temp_unit == "C" else spec.unit
                    self.dialogs.notify(f"已换算 {unit_match[1]} {unit_match[2]} → {formatted}（{unit}）", kind="info", duration_ms=4000)
                else:
                    self.dialogs.notify(f"{attr}: {raw_txt} → {formatted}", kind="info", duration_ms=3500)

            new = "true" if reason else "false"
            if le.property("inpError") != new: le.setProperty("inpError", new); le.style().unpolish(le); le.style().polish(le)
            if reason:
                le.setToolTip(f"⚠ {reason}" + (f"\n{base_tip}" if base_tip else ""))
                self.dialogs.notify(f"⚠  Invalid input: {le.objectName() or 'field'} — {reason}", kind="warn", duration_ms=4000)
            else:
                le.setToolTip(base_tip)
        return _cb

    def _kick_badge_timer(self):
        if (timer := getattr(self, "_badge_timer", None)) is None:
            from tm1.applications.gui.ui.ui_builders import refresh_group_badges
            timer = self._badge_timer = QTimer(self); timer.setSingleShot(True); timer.setInterval(150)
            timer.timeout.connect(lambda: refresh_group_badges(self))
        timer.start()
