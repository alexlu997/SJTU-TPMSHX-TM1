from pathlib import Path

import matplotlib
matplotlib.use("QtAgg")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox, QWidget
from shiboken6 import isValid

from tm1.applications.gui.ui.panels.case_files import shanghai_field_defaults
from tm1.applications.gui.ui.mixins import FluidInputMixin, UIBuilderMixin, ZonePanelMixin
from tm1.applications.gui.ui.shell.wiring import (
    WorkerLink,
    apply_shell_accessibility,
    attach_field_validation,
    attach_stale_listeners,
    build_tpms_geometry_params,
    has_active_tasks,
    init_shell_subsystems,
    make_field_handler,
    redraw_result_fields_safe,
    refresh_fluid_model_visibility,
    refresh_group_badges,
    valid_model_form,
)
from tm1.applications.gui.ui.theme.ui_constants import TOAST_MS_MED
from tm1.data_types.compute_config import AIR_MAX_P_PA, SCO2_P_RANGE_PA
from tm1.model_configs.df_domain import TRAIN_L, TRAIN_T
from tm1.run_control.module_ports import RunControl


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
        self.setCentralWidget(QWidget())
        self.setWindowTitle("SJTU-TPMSHX")
        self.resize(1440, 900)
        self.setMinimumSize(900, 720)
        if (icon_path := Path(__file__).resolve().parents[5] / "assets" / "logos" / "sjtulogosilver.png").exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        self._temp_unit, self._form_revision, self._sco2_nu_parameters, self._close_pending, self._continuous_field_spec = "K", 0, {}, False, None
        init_shell_subsystems(self, control)
        self.setAcceptDrops(True)
        QTimer.singleShot(0, self, self._preview_initial_geometry)

    def showEvent(self, event):
        super().showEvent(event)
        self.worker_link.start()
        self.appearance.schedule_initial_reveal()
        self.appearance.sync_viewport_layout()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.appearance.sync_viewport_layout()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def _mark_grid_edited(self, _txt=None):
        self._user_edited_grid = True

    def dragEnterEvent(self, event):
        mime = event.mimeData()
        event.acceptProposedAction() if (mime.hasUrls() and any(u.toLocalFile().lower().endswith(".json") for u in mime.urls())) else event.ignore()

    def dropEvent(self, event):
        mime = event.mimeData()
        paths = [u.toLocalFile() for u in mime.urls() if u.toLocalFile().lower().endswith(".json")] if mime.hasUrls() else []
        event.acceptProposedAction() if (paths and self.case_files.load_config_path(paths[0])) else event.ignore()

    def _reset_defaults(self):
        self._user_edited_grid = False
        self.case_files.invalidate_results_for_preset_load()
        self._apply_shanghai_defaults()
        self.dialogs.notify("已重置为默认算例参数。", kind="info", duration_ms=TOAST_MS_MED)

    def _apply_shanghai_defaults(self):
        self._form_revision += 1
        self.case_files.active_preset_name = "Shanghai (3D Gyroid)"
        self.case_files.set_shanghai_grid(is_3d=True)
        self.combo_df_mode.setCurrentIndex(self.combo_df_mode.findData("experimental"))
        for attr, val in shanghai_field_defaults(is_3d=True).items():
            if (w := getattr(self, attr, None)) is None:
                continue
            try:
                self._set_temp_K(w, val) if (attr in ("le_TinA", "le_TinB") and val != "") else w.setText(val)
            except Exception:
                pass
        for attr, idx in (
            ("combo_tpms", 1), ("combo_dim", 1), ("combo_dirA", 0), ("combo_dirB", 3),
            ("combo_fluidA", 0), ("combo_fluidB", 1), ("combo_inlet_modeA", 1), ("combo_inlet_modeB", 1),
        ):
            try:
                if (c := getattr(self, attr, None)) is not None and 0 <= idx < c.count():
                    if attr in ("combo_fluidA", "combo_fluidB"):
                        blocked = c.blockSignals(True)
                        c.setCurrentIndex(idx)
                        c.blockSignals(blocked)
                    else:
                        c.setCurrentIndex(idx)
            except Exception:
                pass
        self.combo_sco2_nu_mode.setCurrentIndex(self.combo_sco2_nu_mode.findData("cfd_smooth"))
        self.case_files.set_sco2_nu_parameters({})
        self.chk_allow_extrap.setChecked(True)
        self.chk_zones.setChecked(False)
        self.combo_zone_axis.setCurrentIndex(0)
        self._grid_nx = 2
        self._zone_init_1d(3)
        self._pareto_x_decision = None
        self._pareto_y_trans_inlet = self._pareto_y_trans_outlet = 0.2
        self.optimization.use_current_condition()
        self._user_edited_grid = True
        self._refresh_field_validation()
        self.case_files.resync_undo_baseline()
        refresh_fluid_model_visibility(self)

    def _form_query(self, method, params, apply, *, title="输入错误", on_error=None):
        if method in ("model.tpms_geometry", "model.tpms_point"):
            if not valid_model_form(self, method, params, title):
                return
        revision = self._form_revision

        def current():
            return isValid(self) and not self._close_pending and self._form_revision == revision

        self.worker_link.call(
            method, params,
            lambda res: apply(res) if current() else None,
            lambda err: (QMessageBox.critical(self, title, err["message"]) if on_error is None else on_error(err)) if current() else None,
        )

    def compute_tpms(self, *, on_ready=None):
        params = build_tpms_geometry_params(self)
        if params is None:
            return

        def geometry(result):
            eps, area, dh = result["porosity_frac"], result["a_s_1_m"], result["D_h_m"]
            self._v_eps.setText(f"{eps:.5f}")
            self._v_A0.setText(f"{area:.2f}")
            self._v_Dh.setText(f"{dh * 1000:.4f}")
            self._v_Kss.setText(f"{result['K_ss_W_mK']:.5f}")
            self.dialogs.notify(f"TPMS 几何：ε={eps:.4f}  A₀={area:.1f}  D_h={dh * 1000:.3f} mm", kind="info", duration_ms=5000)
            if self._user_edited_grid:
                if on_ready:
                    on_ready()
                return
            dim = 3 if self.combo_dim.currentIndex() == 1 else 2
            try:
                grid = dict(dimension=dim, L_dom_m=float(self.le_L.text()), H_dom_m=float(self.le_H.text()), D_h_m=dh)
                if dim == 3:
                    try:
                        grid["Lz_m"] = float(self.le_Lz.text())
                    except ValueError:
                        grid["Lz_m"] = 0.02
                    grid["port_wall_refine"] = bool(self.combo_grid.currentData())
                    grid["ports"] = [{(k if k == "dir" else k + "_m"): v for k, v in self._fluid_config(s).items()} for s in "AB"]
                else:
                    grid["alpha"] = 0.4
            except ValueError:
                if on_ready:
                    on_ready()
                return

            def apply_grid(counts):
                if not self._user_edited_grid:
                    for key in ("Nx", "Ny", "Nz")[:dim]:
                        getattr(self, "le_" + key).setText(str(counts[key]))
                if on_ready:
                    on_ready()

            self._form_query("model.suggest_grid", grid, apply_grid)

        self._form_query("model.tpms_geometry", params, geometry, title="几何输入错误")

    def _redraw_temp_if_ready(self):
        redraw_result_fields_safe(self)

    def closeEvent(self, event):
        if self.worker_link.closing:
            super().closeEvent(event)
            return
        if not self._close_pending:
            try:
                saved = bool(self.case_files.save_session())
            except Exception:
                saved = False
            if not saved and QMessageBox.warning(
                self, "会话未保存", "当前输入保存失败。取消关闭可继续编辑或另存配置；放弃将关闭软件，未保存的输入会丢失。",
                QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Discard, QMessageBox.StandardButton.Cancel,
            ) != QMessageBox.StandardButton.Discard:
                event.ignore()
                return
        if has_active_tasks(self):
            event.ignore()
            if not self._close_pending:
                self._close_pending = True
                for page in (self.single_run, self.optimization, self.quick_design):
                    page.cancel()
            self.setEnabled(False)
            self.dialogs.notify("正在关闭 — 等待当前任务安全结束…", kind="info", duration_ms=5000)
            if not hasattr(self, "_close_retry_timer"):
                self._close_retry_timer = QTimer(self)
                self._close_retry_timer.timeout.connect(self.close)
                self._close_retry_timer.start(100)
            return
        self._close_pending = True
        if hasattr(self, "_close_retry_timer"):
            self._close_retry_timer.stop()
        app = QApplication.instance()
        if self.isVisible() and self.testAttribute(Qt.WidgetAttribute.WA_QuitOnClose) and self.worker_link.active and app.quitOnLastWindowClosed():
            app.setQuitOnLastWindowClosed(False)

            def quit_after_last_window():
                for link in app.findChildren(WorkerLink):
                    if link.closing and link.active:
                        link.stopped.connect(quit_after_last_window)
                        return
                app.setQuitOnLastWindowClosed(True)
                if not any(w.isVisible() and w.testAttribute(Qt.WidgetAttribute.WA_QuitOnClose) for w in app.topLevelWidgets()):
                    app.quit()

            self.worker_link.stopped.connect(quit_after_last_window)
        self.worker_link.shutdown()
        self.workbench.close_views()
        self.signals.disconnect_all()
        super().closeEvent(event)

    def _apply_accessibility(self):
        apply_shell_accessibility(self)

    def _attach_field_validation(self):
        attach_field_validation(self)

    def _attach_stale_listeners(self):
        attach_stale_listeners(self)

    def _refresh_field_validation(self):
        for cb in self._field_validators.values():
            cb()

    def _make_field_handler(self, le, spec):
        return make_field_handler(self, le, spec)

    def _kick_badge_timer(self):
        if (timer := getattr(self, "_badge_timer", None)) is None:
            timer = self._badge_timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(150)
            timer.timeout.connect(lambda: refresh_group_badges(self))
        timer.start()
