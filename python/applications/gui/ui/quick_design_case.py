"""Transfer operating conditions and verified fields between the two desktop pages."""
from __future__ import annotations

import csv
from math import isfinite
from pathlib import Path
from uuid import uuid4

from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit

from .window_config import LINE_EDITS


class ImportConditionDialog(QDialog):
    """Collect design targets that the single-run case does not contain."""

    def __init__(self, config, parent):
        super().__init__(parent)
        self.setWindowTitle("从当前算例导入工况")
        form = QFormLayout(self)
        self.hot, self.cold = (("A", "B") if config.fluid_A.T_in_K > config.fluid_B.T_in_K
                               else ("B", "A"))
        for label, side in (("热侧", self.hot), ("冷侧", self.cold)):
            fluid = getattr(config, "fluid_" + side)
            form.addRow(label, QLabel(f"{side} · {fluid.type} · {fluid.T_in_K:g} K · {fluid.P_in_Pa / 1000:g} kPa"))
        self.target_kind = QComboBox()
        self.target_kind.addItem("热侧放热量 [kW]", "Q_kW")
        self.target_kind.addItem("热侧温降 [K]", "dT_h_K")
        self.target = QLineEdit()
        self.hot_limit = QLineEdit()
        self.cold_limit = QLineEdit()
        form.addRow(self.target_kind, self.target)
        form.addRow("热侧允许压损 [%]", self.hot_limit)
        form.addRow("冷侧允许压损 [%]", self.cold_limit)
        self.depth = None
        if not config.is_3d:
            self.depth = QLineEdit()
            form.addRow("二维算例的实际深度 [mm]", self.depth)
        self.error = QLabel()
        self.error.setWordWrap(True)
        form.addRow(self.error)
        buttons = QDialogButtonBox()
        buttons.addButton("导入", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def accept(self):
        fields = [self.target, self.hot_limit, self.cold_limit]
        if self.depth is not None:
            fields.append(self.depth)
        try:
            values = [float(edit.text()) for edit in fields]
            if not all(isfinite(value) and value > 0 for value in values):
                raise ValueError
        except ValueError:
            self.error.setText("请为每个输入填写有限正数。")
            return
        super().accept()


def write_imported_condition(directory, config, flows, dialog):
    """Write the captured operating point in the standard Quick Design case-table units."""
    row = {"case": 1}
    for suffix, role, side in (("h", "hot", dialog.hot), ("c", "cold", dialog.cold)):
        fluid = getattr(config, "fluid_" + side)
        row[role + "_fluid"] = fluid.type
        row[f"T_in_{suffix}_K"] = fluid.T_in_K
        row[f"P_in_{suffix}_kPa"] = fluid.P_in_Pa / 1000
        row["mdot_" + suffix] = flows[f"mass_flow_{side}_kg_s"]
    row[dialog.target_kind.currentData()] = float(dialog.target.text())
    row["dPlim_h"] = float(dialog.hot_limit.text()) / 100
    row["dPlim_c"] = float(dialog.cold_limit.text()) / 100
    directory = Path(directory) / "quick-design"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"condition-{uuid4().hex}.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return path


def load_verified_condition(window, design, case, condition, policy):
    """Apply the verified inputs and open the matching saved 3D field."""
    from tm1.applications.design.verify_3d import build_3d_config
    from tm1.applications.gui.controllers.result_field_loader import build_saved_compute_result

    grid = condition["grid"]
    config = build_3d_config(
        design, case, grid=(grid["Nx"], grid["Ny"], grid["Nz"]),
        port_template=policy["port_template"], port_wall_refine=grid["port_wall_refine"],
        df_mode=policy["df_mode"], k_s=policy["k_s_W_mK"],
    )
    combos = {
        "combo_dim": 1, "combo_zone_axis": 0, "combo_tpms": window.combo_tpms.findText(config.geometry.tpms),
        "combo_grid": window.combo_grid.findData(config.flags.port_wall_refine),
        "combo_df_mode": window.combo_df_mode.findData(config.df_mode),
        "combo_sco2_nu_mode": window.combo_sco2_nu_mode.findData(config.sco2_nu.mode),
    }
    for side in "AB":
        fluid = getattr(config, "fluid_" + side)
        fluid.u_mps = condition["resolved_inlet_u_mps"][side]
        fluid.mass_flow_kg_s = condition["prescribed_mass_flow_kg_s"][side]
        combo = getattr(window, "combo_fluid" + side)
        labels = [combo.itemText(i).lower().replace("₂", "2") for i in range(combo.count())]
        combos["combo_fluid" + side] = labels.index(fluid.type)
        combos["combo_inlet_mode" + side] = getattr(window, "combo_inlet_mode" + side).findData("mass_flow")
        combos["combo_dir" + side] = getattr(config, "bc_" + side).dir
    snapshot = config.to_dict()
    edits = {}
    for name, spec in LINE_EDITS.items():
        section, key = spec.path.split(".")
        value = snapshot[section][key]
        edits[name] = "" if value is None else str(value)
    files = condition["artifacts"]
    mode, result, source, available = build_saved_compute_result(files["result"], metrics_file=files["metrics"])
    if mode != "3d" or source != condition["result_id"] or result.metadata["case_id"] != condition["case_id"]:
        raise ValueError("场文件与所选复核记录不一致")
    preset = dict(line_edits=edits, combos=combos, checks=dict(chk_zones=False, chk_allow_extrap=config.extrap.allow),
                  zone_inputs=dict(rows=[], grid_nx=2, pareto_x_decision=None,
                                   pareto_y_trans_inlet=config.zones.pareto_y_trans_inlet,
                                   pareto_y_trans_outlet=config.zones.pareto_y_trans_outlet),
                  continuous_field=None, sco2_nu_parameters={}, temp_unit="K")
    window.case_files.apply_user_preset(preset, partial=True, show_notice=False,
                                        source_name=f"快速设计 · {design.topo} · 工况 {case.case}")
    result.metadata["config_snapshot"] = snapshot
    window.results.publish(result, result_file=files["result"], source_result_id=source, available_fields=available)
    window.results.refresh_summary()
    window.workbench.update_tab_visibility()
    window.result_export.refresh_export_button()
    window.workbench.switch_tab("3d")
