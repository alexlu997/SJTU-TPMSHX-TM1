from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox, QTableWidgetItem

from tm1.applications.gui.controllers.session_manager import SessionManager
from tm1.applications.gui.ui.widgets.field_factory import _format_decimal_exact
from tm1.applications.gui.ui.theme.ui_constants import TOAST_MS_MED
from tm1.applications.gui.ui.shell.window_config import DOMAIN_SHAPE_NOTICE, LINE_EDITS, validate_domain_shape
from tm1.data_types.validator import convert_temp_decimal, temp_text_to_kelvin

def shanghai_field_defaults(*, is_3d: bool) -> dict[str, str]:
    from tm1.physical_models.grid import SHANGHAI_GRID_2D, SHANGHAI_GRID_3D
    values = {
        "le_L": "0.182", "le_H": "0.042", "le_Lz": "0.042", "le_Lcell": "7.0", "le_t": "0.6", "le_ks": "16.0",
        "le_mass_flowA": "0.02276073333333333", "le_mass_flowB": "0.0864722781",
        "le_uA": "22.058558981502337", "le_TinA": "422.0583382933427", "le_PinA": "192362.40144727775",
        "le_uB": "0.13366189204916", "le_TinB": "300.03908245097393", "le_PinB": "101972.60139558925",
        "le_pipeA_in_ctr": "0.021", "le_pipeA_in_w": "0.042", "le_pipeA_out_ctr": "0.021", "le_pipeA_out_w": "0.042",
        "le_pipeB_in_ctr": "0.154", "le_pipeB_in_w": "0.042", "le_pipeB_out_ctr": "0.028", "le_pipeB_out_w": "0.042",
        "le_pipeA_in_z_ctr": "0.021", "le_pipeA_in_z_w": "0.042", "le_pipeA_out_z_ctr": "0.021", "le_pipeA_out_z_w": "0.042",
        "le_pipeB_in_z_ctr": "0.021", "le_pipeB_in_z_w": "0.042", "le_pipeB_out_z_ctr": "0.021", "le_pipeB_out_z_w": "0.042",
    }
    values.update({f"le_N{a}": str(c) for a, c in zip("xyz", SHANGHAI_GRID_3D if is_3d else SHANGHAI_GRID_2D)})
    return values

def _converted_temp_text(text: str, from_unit, to_unit) -> str:
    kelvin = temp_text_to_kelvin(text, from_unit)
    return _format_decimal_exact(convert_temp_decimal(kelvin, "K", to_unit)) if kelvin.is_finite() else text

class CaseFiles:
    BUILTIN_PRESETS = ["Shanghai (3D Gyroid)", "Shanghai (2D Gyroid)"]
    SESSION_LINE_EDITS = tuple(LINE_EDITS)
    SESSION_COMBOS = (
        "combo_dim", "combo_tpms", "combo_grid", "combo_df_mode", "combo_sco2_nu_mode",
        "combo_fluidA", "combo_fluidB", "combo_inlet_modeA", "combo_inlet_modeB", "combo_dirA", "combo_dirB",
    )
    SESSION_CHECKS = ("chk_zones",)
    FIXED_SOLVER_CHECKS = {"chk_var_rhocp": True, "chk_uniform_inletA_2d": True, "chk_uniform_inletB_2d": True}
    PRESET_COMBOS = SESSION_COMBOS + ("combo_zone_axis",)
    PRESET_CHECKS = SESSION_CHECKS + ("chk_allow_extrap",)
    WORKSPACES = ("A", "B", "C")
    _OPT_PRESET_KEYS = {
        "fixed_port_x_cells", "sco2_nu_parameters", "continuous_field", "optimization_conditions",
        "optimization_controls", "optimization_mass_requirements", "optimization_bounds", "optimization_parametric",
    }

    def __init__(self, window):
        self.window = window
        self.store = SessionManager(parent=window)
        self.active_workspace = self.store.get_active_workspace()
        self.active_preset_name = None

    def _set_study_grid(self, cells):
        grid = self.window.combo_grid
        if grid.count() == 3: grid.removeItem(2)
        if cells is not None: grid.addItem("固定端口分段 " + "/".join(map(str, cells)), list(cells))

    def set_shanghai_grid(self, *, is_3d):
        w = self.window
        from tm1.physical_models.grid import SHANGHAI_GRID_2D, SHANGHAI_GRID_3D
        for axis, count in zip("xyz", SHANGHAI_GRID_3D if is_3d else SHANGHAI_GRID_2D):
            getattr(w, "le_N" + axis).setText(str(count))
        self._set_study_grid(None)
        w.combo_grid.setCurrentIndex(w.combo_grid.findData(True)); w._user_edited_grid = True

    def use_current_sco2_nu_parameters(self):
        from tm1.physical_models.nu_correlations import sco2_effective_nu_config
        self.set_sco2_nu_parameters(asdict(sco2_effective_nu_config()))
        self.window.combo_sco2_nu_mode.setCurrentIndex(self.window.combo_sco2_nu_mode.findData("experimental"))

    def set_sco2_nu_parameters(self, payload):
        w = self.window
        from tm1.data_types.compute_config import Sco2NuConfig
        settings = Sco2NuConfig(**payload).validate()
        parameters = asdict(settings) if payload else {}
        if parameters != w._sco2_nu_parameters:
            w._form_revision += 1; w._sco2_nu_parameters = parameters
        if (label := getattr(w, "lbl_sco2_nu_parameters", None)) is not None:
            label.setText(f"Ceff: G={settings.alpha_G}, D={settings.alpha_D}\n{settings.parameter_version}" if settings.parameter_version else "未导入标定参数")
            label.setToolTip(f"{settings.source}\n{settings.applicability}")
        from tm1.applications.gui.ui.builders.sidebar import refresh_stale_indicator
        refresh_stale_indicator(w)

    def resync_undo_baseline(self):
        w = self.window
        if (stack := getattr(w, "_undo_stack", None)) is not None: stack.clear()
        if (ul := getattr(w, "_undo_last", None)) is None: return
        for name in self.SESSION_LINE_EDITS:
            if (le := getattr(w, name, None)) is not None:
                try: ul[name] = le.text()
                except Exception: pass

    def invalidate_results_for_preset_load(self):
        w = self.window
        w.cache.clear(); w.workbench.volume_ready = False
        w.results.refresh_summary(); w.workbench.update_tab_visibility(); w.result_export.refresh_export_button()

    def apply_user_preset(self, preset, *, show_notice=True, partial=False, source_name=None):
        w = self.window
        if partial:
            if not isinstance(preset, dict): raise ValueError("Preset must be a JSON object.")
            for sec in ("line_edits", "combos", "checks"):
                if not isinstance(preset.get(sec, {}), dict): raise ValueError(f"Invalid {sec}.")
            merged = self.capture_current_preset("Imported parameters")
            unit = preset.get("temp_unit", w._temp_unit)
            if unit != w._temp_unit:
                for name in ("le_TinA", "le_TinB"):
                    if name not in preset.get("line_edits", {}) and getattr(w, name).text().strip():
                        merged["line_edits"][name] = _converted_temp_text(getattr(w, name).text(), w._temp_unit, unit)
            for name, value in preset.items():
                if name in ("line_edits", "combos", "checks"): merged[name].update(value)
                else: merged[name] = value
            if "chk_port_wall_refine" in preset.get("checks", {}) and "combo_grid" not in preset.get("combos", {}):
                merged["combos"]["combo_grid"] = int(preset["checks"]["chk_port_wall_refine"])
            if merged["combos"].get("combo_grid") != 2 and "fixed_port_x_cells" not in preset:
                merged.pop("fixed_port_x_cells", None)
            preset = merged

        self.validate_preset(preset)
        notice = self.solver_settings_notice(preset)
        if not partial and preset.get("zone_inputs") is None:
            preset = deepcopy(preset); checks = preset.setdefault("checks", {})
            if preset.get("continuous_field") is None:
                if checks.get("chk_zones"):
                    notice += ("\n" if notice else "") + "旧会话未保存分区数据，已关闭分区并清空分区表；请重新载入完整分区配置或设置分区后再计算。"
                checks["chk_zones"] = False
            preset.setdefault("combos", {})["combo_zone_axis"] = 0
            preset["zone_inputs"] = {"rows": [], "grid_nx": 2, "pareto_x_decision": None, "pareto_y_trans_inlet": 0.2, "pareto_y_trans_outlet": 0.2}

        w._form_revision += 1; self.invalidate_results_for_preset_load()
        unit = preset.get("temp_unit", "K")
        if unit in ("K", "C"):
            if unit != w._temp_unit: w._discard_temperature_history()
            w._temp_unit = unit
            if hasattr(w, "_sync_temp_unit_labels"): w._sync_temp_unit_labels()

        allowed_edits, allowed_checks = set(self.SESSION_LINE_EDITS), set(self.PRESET_CHECKS)
        for name, txt in (preset.get("line_edits") or {}).items():
            if name in allowed_edits and (le := getattr(w, name, None)) is not None:
                try: le.setText(str(txt))
                except Exception: pass
        self.set_sco2_nu_parameters(preset.get("sco2_nu_parameters", {}))
        self._set_study_grid(preset.get("fixed_port_x_cells"))

        combos = dict(preset.get("combos") or {})
        for k, dv in (("combo_df_mode", 0), ("combo_sco2_nu_mode", 0), ("combo_inlet_modeA", 0), ("combo_inlet_modeB", 0), ("combo_grid", int((preset.get("checks") or {}).get("chk_port_wall_refine", False)))):
            combos.setdefault(k, dv)
        for name in self.PRESET_COMBOS:
            if name in combos and (c := getattr(w, name, None)) is not None:
                try:
                    if 0 <= (idx := int(combos[name])) < c.count():
                        if name in ("combo_fluidA", "combo_fluidB"): c.blockSignals(True); c.setCurrentIndex(idx); c.blockSignals(False)
                        else: c.setCurrentIndex(idx)
                except Exception: pass
        for name, val in (preset.get("checks") or {}).items():
            if name in allowed_checks and (b := getattr(w, name, None)) is not None:
                try: b.setChecked(bool(val))
                except Exception: pass

        if (zones := preset.get("zone_inputs")) is not None:
            w._grid_nx = zones["grid_nx"]; table, rows = w.zone_table, zones["rows"]; table.setRowCount(len(rows))
            for r, row in enumerate(rows):
                for c, val in enumerate(row): table.setItem(r, c, QTableWidgetItem(val))
            from tm1.applications.gui.ui.widgets.zone_table import zone_resize
            zone_resize(w)
            w._pareto_x_decision, w._pareto_y_trans_inlet, w._pareto_y_trans_outlet = zones["pareto_x_decision"], zones["pareto_y_trans_inlet"], zones["pareto_y_trans_outlet"]
        w._continuous_field_spec = deepcopy(preset.get("continuous_field"))
        w.optimization.restore_study(preset, partial=partial)
        w._user_edited_grid = True; w._refresh_field_validation(); self.resync_undo_baseline()
        self.active_preset_name = (source_name if source_name is not None else preset.get("name")) or None
        from tm1.applications.gui.ui.builders.fluids import refresh_fluid_model_visibility
        refresh_fluid_model_visibility(w)
        if notice and show_notice: QMessageBox.information(w, "工况设置已更新", notice)
        return notice

    def solver_settings_notice(self, payload):
        checks, combos, edits = payload.get("checks") or {}, payload.get("combos") or {}, payload.get("line_edits") or {}
        updates = [
            f"流体 {s} 的二维入口采用开口内均匀速度" for s in ("A", "B")
            if checks.get(f"chk_uniform_inlet{s}_2d") is False or (f"chk_uniform_inlet{s}_2d" not in checks and combos.get("combo_dim") == 0 and f"le_pipe{s}_in_w" in edits)
        ]
        if checks.get("chk_wall_refine_3d") is True: updates.append("三维网格不再额外增加六壁面细化层")
        if checks.get("chk_var_rhocp") is False: updates.append("启用局部密度热输运")
        return "" if not updates else "已按当前求解设置载入：\n" + "\n".join(updates) + "\n这些设置与原文件不同，重新计算的结果可能变化；原文件和已保存结果未修改。"

    def validate_preset(self, preset, *, complete=False):
        w = self.window
        if not isinstance(preset, dict): raise ValueError("Preset must be a JSON object.")
        if "ui_state" in preset:
            from tm1.applications.gui.ui.vis3d.constants import validate_color_range_state
            if not isinstance(preset["ui_state"], dict): raise ValueError("Invalid saved UI state")
            views = preset["ui_state"].get("volume_color_ranges", {})
            if not isinstance(views, dict) or set(views) - {"results", "optimization"}: raise ValueError("Invalid saved 3D views")
            for state in views.values(): validate_color_range_state(state)
        if complete and set(preset) - self._OPT_PRESET_KEYS != {"name", "temp_unit", "line_edits", "combos", "checks", "zone_inputs"}:
            raise ValueError("Incomplete or unsupported preset fields.")

        from tm1.data_types.compute_config import Sco2NuConfig, ZoneInputConfig, validate_fixed_port_grid
        parameters = Sco2NuConfig(**preset.get("sco2_nu_parameters", {})).validate()
        temp_unit = preset.get("temp_unit", "K")
        if temp_unit not in ("K", "C"): raise ValueError("Unsupported temperature unit.")
        combos = preset.get("combos", {})
        if not isinstance(combos, dict): raise ValueError("Invalid combos.")

        def _preset_fluid(side):
            from tm1.applications.gui.ui.shell.window_config import _parse_fluid_label
            cname = f"combo_fluid{side}"; widget = getattr(w, cname, None)
            if cname in combos:
                idx = combos[cname]
                if type(idx) is not int or widget is None or not 0 <= idx < widget.count(): raise ValueError(f"Unsupported selection: {cname}")
                label = widget.itemText(idx).strip().lower().replace("₂", "2")
                if label in ("air", "water", "sco2", "co2"): return label
                raise ValueError(f"Unsupported fluid label {widget.itemText(idx)!r}")
            return _parse_fluid_label(widget)

        conditions, requirements = preset.get("optimization_conditions"), preset.get("optimization_mass_requirements")
        if conditions is not None or requirements is not None:
            from tm1.applications.optimization.optimization_job import validate_condition_air_pressures, validate_condition_table
            from tm1.model_configs.model_parameters import air_pressure_limit_error_zh
            table = {"conditions": conditions} | ({} if requirements is None else {"mass_requirements": requirements})
            validate_condition_air_pressures(validate_condition_table(table), _preset_fluid("A"), _preset_fluid("B"), error_text=air_pressure_limit_error_zh)
        if "optimization_bounds" in preset:
            b = preset["optimization_bounds"]
            if not isinstance(b, dict) or set(b) != {"L", "t"} or any(not isinstance(p, list) or len(p) != 2 for p in b.values()):
                raise ValueError("Optimization bounds need L and t pairs")
            ZoneInputConfig(enabled=True, axis="continuous", config=dict(n_ctrl_x=1, n_ctrl_y=1, symmetric_y=False, spline_order=1, L_bounds=b["L"], t_bounds=b["t"], x_decision=[b["L"][0], b["t"][0]])).validate()
        if "optimization_controls" in preset:
            ctrl = preset["optimization_controls"]
            if not isinstance(ctrl, dict) or set(ctrl) != set("xyz") or any(type(v) is not int or not 1 <= v <= 99 for v in ctrl.values()):
                raise ValueError("Optimization control counts must be integers in 1..99 for X/Y/Z")
        if "optimization_parametric" in preset:
            from tm1.applications.gui.ui.panels.parametric_opt_config import validate_parametric_draft
            validate_parametric_draft(preset["optimization_parametric"])
        if combos.get("combo_sco2_nu_mode", 0) == 1: replace(parameters, mode="experimental").validate()
        validate_domain_shape(combos.get("combo_shape", 0))
        if any(name.startswith("combo_edge_") for name in combos): raise ValueError(DOMAIN_SHAPE_NOTICE)

        for section, allowed in (
            ("line_edits", self.SESSION_LINE_EDITS), ("combos", self.PRESET_COMBOS + ("combo_shape",)),
            ("checks", self.PRESET_CHECKS + tuple(self.FIXED_SOLVER_CHECKS) + ("chk_port_wall_refine", "chk_wall_refine_3d")),
        ):
            values = preset.get(section, {})
            if not isinstance(values, dict): raise ValueError(f"Invalid {section}.")
            if section == "line_edits": values = {k: v for k, v in values.items() if k not in ("le_mesh_density", "le_rho_s")}
            required = {n for n in allowed if getattr(w, n, None) is not None}
            if section == "combos":
                required.add("combo_shape")
                for opt in ("combo_sco2_nu_mode", "combo_grid"):
                    if opt not in values: required.discard(opt)
            for side in "AB":
                if (opt := ("combo_inlet_mode" if section == "combos" else "le_mass_flow") + side) not in values: required.discard(opt)
            if section == "checks": required |= set(values) & (set(self.FIXED_SOLVER_CHECKS) | {"chk_port_wall_refine", "chk_wall_refine_3d"})
            if complete and set(values) != required: raise ValueError(f"Incomplete or unsupported {section}: {sorted(set(values) ^ required)}")
            for name, value in values.items():
                if name not in allowed: continue
                if section == "line_edits":
                    if type(value) not in (str, int, float): raise ValueError(f"Invalid text field: {name}")
                    spec = LINE_EDITS[name]
                    mass_mode = combos.get("combo_dim") == 1 and combos.get("combo_inlet_mode" + name[-1]) == 1
                    if not str(value).strip() or (spec.when == "velocity" and mass_mode) or (spec.when == "mass_flow" and not mass_mode): continue
                    try:
                        number = float(value)
                        if not math.isfinite(number): raise ValueError()
                        if spec.family == "count": int(str(value))
                    except (TypeError, ValueError):
                        raise ValueError(f"Invalid numeric field: {name}") from None
                    if spec.family == "temp":
                        kelvin = float(temp_text_to_kelvin(str(value), temp_unit))
                        if not (math.isfinite(kelvin) and kelvin > 0): raise ValueError(f"{name}: Must be above 0 K")
                    if name in ("le_PinA", "le_PinB"):
                        from tm1.model_configs.model_parameters import air_max_pressure_pa, air_pressure_limit_error_zh
                        if _preset_fluid(name[-1]) == "air" and number >= air_max_pressure_pa(): raise ValueError(f"{name}: {air_pressure_limit_error_zh(name[-1])}")
                elif section == "combos":
                    widget = getattr(w, name, None)
                    if name in ("combo_dirA", "combo_dirB"):
                        count = 6 if combos.get("combo_dim", w.combo_dim.currentIndex() if hasattr(w, "combo_dim") else 0) == 1 else 4
                    elif name == "combo_grid": count = 3 if "fixed_port_x_cells" in preset else 2
                    else: count = widget.count() if widget else 0
                    if type(value) is not int or (widget is not None and not 0 <= value < count): raise ValueError(f"Unsupported selection: {name}")
                elif section == "checks" and type(value) is not bool:
                    raise ValueError(f"Invalid checkbox: {name}")

        if "fixed_port_x_cells" in preset:
            if combos.get("combo_grid") != 2: raise ValueError("固定端口分段必须选择对应的网格方案。")
            validate_fixed_port_grid(
                preset["fixed_port_x_cells"], nx=int(preset.get("line_edits", {}).get("le_Nx", 0)),
                is_3d=combos.get("combo_dim") == 1, port_wall_refine=preset.get("checks", {}).get("chk_port_wall_refine", False),
            )
        if (continuous := preset.get("continuous_field")) is not None:
            ZoneInputConfig(enabled=True, axis="continuous", config=continuous).validate()
            if ("n_ctrl_z" in continuous) != (combos.get("combo_dim") == 1): raise ValueError("Continuous field dimension must match the saved case")
            if not preset.get("checks", {}).get("chk_zones"): raise ValueError("Continuous field requires enabled spatial design")
        zones = preset.get("zone_inputs")
        if complete and ("temp_unit" not in preset or zones is None): raise ValueError("Incomplete configuration: missing unit or zone inputs.")
        if zones is None: return
        if not isinstance(zones, dict) or set(zones) != {"rows", "grid_nx", "pareto_x_decision", "pareto_y_trans_inlet", "pareto_y_trans_outlet"}:
            raise ValueError("Incomplete or unsupported zone inputs.")
        if (axis := combos.get("combo_zone_axis")) not in (0, 1, 2): raise ValueError("Zone inputs require an explicit axis.")
        rows, nx = zones["rows"], zones["grid_nx"]
        if type(nx) is not int or nx < 1 or not isinstance(rows, list): raise ValueError("Invalid zone grid size.")
        if axis == 2 and len(rows) % nx: raise ValueError("Zone rows do not match grid size.")
        if any(not isinstance(row, list) or len(row) != (6 if axis == 2 else 4) or any(not isinstance(v, str) for v in row) for row in rows):
            raise ValueError("Invalid zone table.")
        if preset.get("checks", {}).get("chk_zones") and continuous is None:
            try:
                if not rows or any(not math.isfinite(float(v)) for row in rows for v in row): raise ValueError()
            except ValueError:
                raise ValueError("Enabled zones require complete numeric rows.") from None
        decision, numbers = zones["pareto_x_decision"], [zones["pareto_y_trans_inlet"], zones["pareto_y_trans_outlet"]]
        if decision is not None:
            if not isinstance(decision, list) or len(decision) != 36: raise ValueError("Pareto decision must contain 36 values.")
            numbers += decision
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in numbers): raise ValueError("Invalid Pareto input.")

    def capture_current_preset(self, name):
        w = self.window
        payload = {
            "name": name, "temp_unit": getattr(w, "_temp_unit", "K"),
            "line_edits": {}, "combos": {"combo_shape": 0}, "checks": {},
            "sco2_nu_parameters": dict(getattr(w, "_sco2_nu_parameters", {})),
        }
        if getattr(w, "_continuous_field_spec", None) is not None and w.chk_zones.isChecked():
            payload["continuous_field"] = deepcopy(w._continuous_field_spec)
        payload.update(w.optimization.capture_study())
        for sec, names, getter in (
            ("line_edits", self.SESSION_LINE_EDITS, lambda obj: obj.text()),
            ("combos", self.PRESET_COMBOS, lambda obj: int(obj.currentIndex())),
            ("checks", self.PRESET_CHECKS, lambda obj: bool(obj.isChecked())),
        ):
            for n in names:
                if (obj := getattr(w, n, None)) is not None:
                    try: payload[sec][n] = getter(obj)
                    except Exception: pass
        if payload["combos"].get("combo_grid") == 2: payload["fixed_port_x_cells"] = list(w.combo_grid.currentData())
        payload["checks"].update(self.FIXED_SOLVER_CHECKS)
        if hasattr(w, "zone_table"):
            table, decision = w.zone_table, getattr(w, "_pareto_x_decision", None)
            payload["zone_inputs"] = {
                "rows": [[table.item(r, c).text() if table.item(r, c) else "" for c in range(table.columnCount())] for r in range(table.rowCount())],
                "grid_nx": w._grid_nx, "pareto_x_decision": list(map(float, decision)) if decision is not None else None,
                "pareto_y_trans_inlet": getattr(w, "_pareto_y_trans_inlet", 0.2), "pareto_y_trans_outlet": getattr(w, "_pareto_y_trans_outlet", 0.2),
            }
        return payload

    def load_named_preset(self, name):
        w = self.window
        if name not in self.BUILTIN_PRESETS: return
        self.invalidate_results_for_preset_load(); w._apply_shanghai_defaults()
        if name == "Shanghai (2D Gyroid)": w.combo_dim.setCurrentIndex(0); self.set_shanghai_grid(is_3d=False)
        self.active_preset_name = name; self.resync_undo_baseline()
        w.dialogs.notify(f"已载入预设：{name}。", kind="info", duration_ms=5000)

    def save_current_as_preset(self):
        w = self.window
        name, ok = QInputDialog.getText(w, "Save Preset", "Preset name:", text="my_preset")
        if not ok or not (name := name.strip()): return
        try:
            w._refresh_field_validation(); preset = self.capture_current_preset(name)
            for field in self.SESSION_LINE_EDITS:
                if getattr(w, field).property("inpError") == "true": raise ValueError(f"Invalid numeric field: {field}")
            self.validate_preset(preset, complete=True)
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(w, "预设未保存", str(exc)); return
        presets = [p for p in self.store.load_user_presets() if p.get("name") != name] + [preset]
        if not self.store.save_user_presets(presets):
            QMessageBox.warning(w, "预设未保存", "无法写入用户预设，当前输入保持不变。请检查用户数据目录。"); return
        w.dialogs.notify(f"Saved preset: {name}.", kind="success", duration_ms=5000)

    def switch_workspace(self, new):
        w = self.window
        if new not in self.WORKSPACES or new == self.active_workspace: return
        from tm1.applications.gui.ui.panels.background_tasks import has_active_tasks
        if has_active_tasks(w): QMessageBox.information(w, "任务仍在运行", "请等待当前任务结束后再切换工作区。"); return
        try: saved = bool(self.save_session())
        except Exception: saved = False
        if not saved: QMessageBox.warning(w, "会话未保存", "当前输入保存失败，已取消切换工作区。请先保存当前配置。"); return
        self.active_workspace = new; self.invalidate_results_for_preset_load()
        try: w._apply_shanghai_defaults(); self.restore_session()
        except Exception as e: QMessageBox.warning(w, "Workspace switch", str(e))
        self.rebuild_workspace_menu()
        if hasattr(w, "_refresh_workbench_navigation"): w._refresh_workbench_navigation()
        try: wrote = bool(self.store.set_active_workspace(new))
        except Exception: wrote = False
        w.dialogs.notify(
            f"已切换到工作区 {new}。" if wrote else f"已切换到工作区 {new}，但写入当前工作区标记失败；下次启动可能恢复为 A。",
            kind="info" if wrote else "warn", duration_ms=4000 if wrote else 8000,
        )

    def rebuild_workspace_menu(self):
        if (menu := getattr(self.window, "_workspace_menu", None)) is None: return
        menu.clear()
        for ws in self.WORKSPACES:
            menu.addAction(f"{'● ' if ws == self.active_workspace else '   '}Workspace {ws}").triggered.connect(lambda _c=False, n=ws: self.switch_workspace(n))

    def save_session(self):
        w = self.window; w._refresh_field_validation(); payload = self.capture_current_preset("Last session")
        from tm1.applications.gui.ui.shell.window_config import inlet_input_active
        if any(getattr(w, n).property("inpError") == "true" for n in self.SESSION_LINE_EDITS if inlet_input_active(w, n)): return False
        try: self.validate_preset(payload)
        except (TypeError, ValueError): return False
        payload["preset_source"] = self.active_preset_name
        tab = "result" if w.workbench.active_tab in ("temp", "pres", "vel", "3d", "2d_view") else w.workbench.active_tab
        ranges = dict(getattr(w, "_volume_color_ranges", {}))
        for key, panel in (("results", w.canvas_3d), ("optimization", w.optimization.volume_panel)):
            if panel is not None: ranges[key] = panel.color_range_state()
        payload["ui_state"] = {
            "active_tab": tab, "left_collapsed": not w.appearance.is_drawer_open(), "result_view": w.workbench.result_view,
            "parameter_width": max(320, min(520, getattr(w, "_param_width", 376))), "parameter_page": getattr(w, "_param_page", 0),
            "result_summary_visible": w.btn_result_summary.isChecked(), "volume_color_ranges": ranges,
        }
        try:
            import base64 as _b64
            payload["geometry"] = _b64.b64encode(bytes(w.saveGeometry())).decode("ascii")
            payload["win_state"] = _b64.b64encode(bytes(w.saveState())).decode("ascii")
        except Exception: pass
        return bool(self.store.save_session(payload, self.active_workspace))

    def restore_session(self):
        from PySide6.QtCore import QByteArray, QTimer
        w, ws = self.window, self.active_workspace
        if (payload := self.store.load_session(ws)) is None: return
        try:
            self.validate_preset(payload)
        except (TypeError, ValueError) as error:
            backup = self.store.quarantine_session(ws)
            msg = f"{error}\n已保留当前算例。"
            if backup is not None: msg += f"\n原会话已保存在：{backup}"
            elif self.store.session_path(ws).exists(): msg += "\n原会话备份失败，已阻止覆盖。请检查用户数据目录的写入权限后重试保存。"
            QTimer.singleShot(0, w, lambda: QMessageBox.warning(w, "会话未恢复", msg)); return

        restored, saved_unit = deepcopy(payload), payload.get("temp_unit", "K")
        edits = restored.setdefault("line_edits", {})
        for name in ("le_TinA", "le_TinB"):
            if name not in edits: edits[name] = _converted_temp_text(getattr(w, name).text(), w._temp_unit, "K")
            elif saved_unit == "C" and str(edits[name]).strip(): edits[name] = _converted_temp_text(str(edits[name]), "C", "K")
        restored["temp_unit"] = "K"
        notice = self.apply_user_preset(restored, show_notice=False, source_name=payload.get("preset_source") or "")
        if notice: QTimer.singleShot(0, w, lambda: QMessageBox.information(w, "工况设置已更新", notice))
        import base64 as _b64
        for key, fn in (("geometry", w.restoreGeometry), ("win_state", w.restoreState)):
            if (b64 := payload.get(key)):
                try: fn(QByteArray(_b64.b64decode(b64)))
                except Exception: pass
        ui = payload.get("ui_state") or {}
        w._volume_color_ranges = deepcopy(ui.get("volume_color_ranges", {}))
        if w.canvas_3d is not None: w.canvas_3d.restore_color_ranges(w._volume_color_ranges.get("results", {}))
        w.optimization.restore_volume_ranges(w._volume_color_ranges.get("optimization", {}))
        try:
            if w.appearance.is_focused(): w.appearance.toggle_focus()
            if (rvw := ui.get("result_view")) in ("2d", "3d"):
                w.workbench.result_view = rvw
                if (paint := getattr(w, "_paint_result_seg", None)) is not None: paint()
            if isinstance(width := ui.get("parameter_width", 376), (int, float)): w._param_width = max(320, min(520, int(width)))
            w.btn_result_summary.setChecked(bool(ui.get("result_summary_visible", True)))
            if (tab := ui.get("active_tab")) in ("layout", "result", "pareto") and tab != w.workbench.active_tab: w.workbench.switch_tab(tab)
            w.appearance.sync_drawer_visibility()
        except Exception: pass

    def load_sco2_nu_parameters(self):
        w = self.window
        path, _ = QFileDialog.getOpenFileName(w, "导入 sCO₂ Nu 标定参数", "", "JSON (*.json)")
        if not path: return False
        try:
            from tm1.data_types.compute_config import Sco2NuConfig
            settings = Sco2NuConfig(**json.loads(Path(path).read_text(encoding="utf-8")))
            replace(settings, mode="experimental").validate()
            self.set_sco2_nu_parameters(asdict(settings))
            return True
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(w, "标定参数无法加载", str(exc)); return False

    def save_config(self):
        w = self.window
        path, _ = QFileDialog.getSaveFileName(w, "Save Config", "SJTU-TPMSHX_config.json", "JSON Files (*.json)")
        if not path: return False
        try:
            preset = self.capture_current_preset(Path(path).stem); self.validate_preset(preset, complete=True)
            if not self.store._atomic_write_json(Path(path), {"config_format": 1, "preset": preset}): raise OSError(f"Cannot save configuration: {path}")
        except Exception as e:
            QMessageBox.critical(w, "Save Error", str(e)); return False
        w.dialogs.notify(f"已保存配置：{path}", kind="success", duration_ms=TOAST_MS_MED)
        return True

    def load_config(self):
        path, _ = QFileDialog.getOpenFileName(self.window, "Load Config", "", "JSON Files (*.json)")
        return self.load_config_path(path) if path else False

    def load_config_path(self, path):
        w = self.window
        try:
            with open(path, "r", encoding="utf-8") as f: payload = json.load(f)
            if not isinstance(payload, dict): raise ValueError("Configuration must be a JSON object.")
            legacy = partial = False
            if "config_format" in payload:
                if type(payload["config_format"]) is not int or payload["config_format"] != 1 or set(payload) != {"config_format", "preset"}:
                    raise ValueError("Unsupported configuration format.")
                preset = payload["preset"]; self.validate_preset(preset, complete=True)
            elif "line_edits" in payload: preset, partial = payload, True
            elif "presets" in payload:
                if not isinstance(presets := payload["presets"], list) or not presets: raise ValueError("Preset library must contain at least one preset.")
                preset = presets[0]; self.validate_preset(preset)
            else: legacy, partial, preset = True, True, self.legacy_config_preset(payload)
            self.apply_user_preset(preset, partial=partial)
        except Exception as e:
            QMessageBox.critical(w, "Load Error", str(e)); return False
        if legacy:
            msg = "已导入旧文件中保存的字段；这不是完整工况恢复。旧格式没有保存流体、温度单位、维度/Lz/Nz、第二横向端口、外推、flags 和分区；这些输入保持当前值，请核对后计算。"
            QMessageBox.warning(w, "旧配置不完整", msg)
        else:
            msg = f"已载入配置：{path}"
        w.dialogs.notify(msg, kind="info", duration_ms=TOAST_MS_MED)
        return True

    def legacy_config_preset(self, payload):
        edits = {
            "L": "le_L", "H": "le_H", "Nx": "le_Nx", "Ny": "le_Ny", "L_cell": "le_Lcell", "t": "le_t", "k_s": "le_ks",
            "u_A": "le_uA", "T_inA": "le_TinA", "P_inA": "le_PinA", "u_B": "le_uB", "T_inB": "le_TinB", "P_inB": "le_PinB",
            **{f"pipe{s}_{p}_{f}": f"le_pipe{s}_{p}_{f}" for s in "AB" for p in ("in", "out") for f in ("ctr", "w")},
        }
        if not payload or set(payload) - (set(edits) | {"tpms_type", "df_mode", "dir_A", "dir_B", "T_s_init", "rho_s"}):
            raise ValueError("Incomplete or unsupported configuration payload.")
        if payload.get("T_s_init", "") != "": raise ValueError("T_s_init is no longer a GUI input; cannot restore it.")
        preset = {"temp_unit": self.window._temp_unit, "line_edits": {n: payload[k] for k, n in edits.items() if k in payload}, "combos": {}, "checks": {}}
        for key, name, by_data in (("tpms_type", "combo_tpms", False), ("df_mode", "combo_df_mode", True)):
            if key in payload:
                combo = getattr(self.window, name)
                if (idx := combo.findData(payload[key]) if by_data else combo.findText(payload[key])) < 0:
                    raise ValueError(f"Unsupported {key}: {payload[key]}")
                preset["combos"][name] = idx
        for s in ("A", "B"):
            if f"dir_{s}" in payload: preset["combos"][f"combo_dir{s}"] = payload[f"dir_{s}"]
            if f"u_{s}" in payload: preset["combos"][f"combo_inlet_mode{s}"] = 0
        self.validate_preset(preset)
        return preset
