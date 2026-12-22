from __future__ import annotations
from decimal import Decimal, InvalidOperation
import math
from PySide6.QtWidgets import QMessageBox
from tm1.applications.gui.ui.widgets.field_factory import _format_decimal_exact
from tm1.applications.gui.ui.theme.ui_constants import TOAST_MS_MED
from tm1.data_types.validator import convert_temp_decimal, temp_text_to_kelvin

def _fluid_styles() -> dict:
    try:
        from tm1.applications.gui.ui.theme.theme import _build_styles
        s = _build_styles()
        return {'VAL': s.get('VAL', ''), 'VAL_WARN': s.get('VAL_WARN', '')}
    except Exception:
        return {'VAL': '', 'VAL_WARN': ''}

class FluidInputMixin:
    def _auto_fill_fluid(self, fluid: str):
        from dataclasses import asdict
        from tm1.applications.gui.ui.panels.model_queries import model_fields, valid_model_form
        from tm1.applications.gui.ui.shell.window_config import (
            config_from_window, df_mode_from_window, fluid_types_from_window, mass_flow_active, sco2_nu_from_window,
        )
        mass_flow = mass_flow_active(self, fluid)
        try:
            types = fluid_types_from_window(self)
            params = model_fields(self, fluid, mass_flow=mass_flow)
            params.update(fluid=types[fluid], sco2_nu=asdict(sco2_nu_from_window(self)),
                          co2_geometry='co2' in types.values(), df_mode=df_mode_from_window(self))
        except ValueError as exc:
            QMessageBox.critical(self, "流体输入错误", str(exc)); return
        if not valid_model_form(self, 'model.tpms_point', params, '流体输入错误', pending_speed=mass_flow): return
        def point(): self._form_query('model.tpms_point', params, lambda r: self._display_fluid(fluid, r), title="流体输入错误")
        def resolved(speeds):
            for side in 'AB':
                if mass_flow_active(self, side): getattr(self, 'le_u' + side).setText(format(speeds[f'u_{side}_mps'], '.17g'))
            params['u_mps'] = speeds[f'u_{fluid}_mps']; point()
        def resolve():
            try: cfg = config_from_window(self, strict=True)
            except ValueError as exc: QMessageBox.critical(self, "流体输入错误", str(exc)); return
            self._form_query('case.resolve_inlet_flow', {'config': cfg.to_dict()}, resolved, title="流体输入错误")
        self.compute_tpms(on_ready=resolve if mass_flow else point)

    def _display_fluid(self, fluid, r):
        Re, (re_lo, re_hi) = r['Re'], r['re_window']
        styles = _fluid_styles()
        re_tag = f"  (< {re_lo:g}!)" if Re < re_lo else (f"  (> {re_hi:g}!)" if Re > re_hi else "")
        self.dialogs.notify(
            f"流体 {fluid} 已填充。  Re={Re:.0f}{re_tag}  Nu={r['Nu']:.2f}  dP/L={r['dP_per_L_Pa_m']:.1f} Pa/m",
            kind="info", duration_ms=TOAST_MS_MED,
        )
        s = 'A' if fluid == 'A' else 'B'
        getattr(self, f'_v_rho{s}').setText(f"{r['rho_kg_m3']:.4f}")
        re_lbl = getattr(self, f'_v_Re{s}'); re_lbl.setText(f"{Re:.1f}{re_tag}"); re_lbl.setStyleSheet(styles['VAL_WARN'] if re_tag else styles['VAL'])
        getattr(self, f'_v_Nu{s}').setText(f"{r['Nu']:.4f}")
        getattr(self, f'_v_dPL{s}').setText(f"{r['dP_per_L_Pa_m']:.1f}")
        if (details := getattr(self, f'_fluid_computed_{fluid}', None)) is not None: details._set_expanded(True)

    def auto_fill_fluid_a(self): self._auto_fill_fluid('A')
    def auto_fill_fluid_b(self): self._auto_fill_fluid('B')

    def _apply_fluid_defaults(self, side):
        combo = getattr(self, f'combo_fluid{side}', None) if side in ('A', 'B') else None
        if combo is None or (defaults := self._FLUID_DEFAULTS.get(name := combo.currentText().strip())) is None: return
        T_val, ul = convert_temp_decimal(Decimal(str(defaults['T'])), 'K', self._temp_unit), getattr(self, '_undo_last', None)
        for attr, txt in ((f'le_u{side}', f"{defaults['u']:.3g}"), (f'le_Tin{side}', f"{T_val:.2f}"), (f'le_Pin{side}', f"{defaults['P']:.0f}")):
            if (le := getattr(self, attr, None)) is not None:
                try:
                    le.setText(txt)
                    if ul is not None: ul[attr] = txt
                except Exception: continue
        if (validator := getattr(self, '_field_validators', {}).get(f'le_Pin{side}')) is not None: validator()
        self.dialogs.notify(f"流体 {side} → {name}：u={defaults['u']:.3g} m/s · T={defaults['T']:.1f} K · P={defaults['P']:.0f} Pa", kind="info", duration_ms=4000)

    def _wire_fluid_defaults(self):
        for side in ('A', 'B'):
            if (combo := getattr(self, f'combo_fluid{side}', None)) is not None:
                combo.currentIndexChanged.connect(lambda _i, s=side: self._apply_fluid_defaults(s))

    def _temp_to_K(self, le): return float(temp_text_to_kelvin(le.text(), self._temp_unit))
    def _set_temp_K(self, le, kelvin_value): le.setText(_format_decimal_exact(convert_temp_decimal(Decimal(str(kelvin_value)), 'K', self._temp_unit)))

    def _sync_temp_unit_labels(self):
        unit = "°C" if getattr(self, '_temp_unit', 'K') == 'C' else "K"
        for name in ('le_TinA', 'le_TinB'):
            if (le := getattr(self, name, None)) is not None and hasattr(le, 'set_unit'): le.set_unit(unit)
        for attr in ('_lbl_TinA_unit', '_lbl_TinB_unit'):
            if (lbl := getattr(self, attr, None)) is not None:
                try: lbl.setText(lbl.text().replace("[K]", f"[{unit}]").replace("[°C]", f"[{unit}]"))
                except Exception: pass

    def _discard_temperature_history(self):
        history = getattr(self, '_field_history', {})
        for name in ('le_TinA', 'le_TinB'): history.pop(name, None)

    def _toggle_temp_unit(self):
        from tm1.applications.gui.ui.widgets.expr_eval import eval_expr, is_expression
        from tm1.applications.gui.ui.widgets.layout_drawer import refresh_last_2d_thumbnail
        from tm1.applications.gui.ui.plotting.plot_2d_results import redraw_result_fields
        self._refresh_field_validation()
        cur, new_unit = self._temp_unit, ('C' if self._temp_unit == 'K' else 'K')
        for name in ('le_TinA', 'le_TinB'):
            if (field := getattr(self, name, None)) is None: continue
            text = field.text().strip()
            try:
                value = Decimal(text)
                if not value.is_finite(): continue
            except InvalidOperation:
                expr_val = eval_expr(text) if is_expression(text) else None
                if expr_val is None or not math.isfinite(expr_val): continue
                value = Decimal(str(expr_val))
            field.setText(_format_decimal_exact(convert_temp_decimal(value, cur, new_unit)))
        self._temp_unit = new_unit; self._form_revision += 1
        self._sync_temp_unit_labels(); self._refresh_field_validation(); self._discard_temperature_history()
        self.case_files.resync_undo_baseline(); self.results.refresh_summary()
        redraw_result_fields(self); refresh_last_2d_thumbnail(self)
        self.dialogs.notify(f"温度显示单位已切换为 {'°C' if self._temp_unit == 'C' else 'K'}。", kind="info", duration_ms=3000)

    def _update_tout(self, t_idx: int): self.results.refresh_summary()
    def _dir_int(self, combo): return combo.currentIndex()

    def _on_dir_changed(self):
        from tm1.data_types.validator import cross_axes_for_dir
        for combo, prefix in ((self.combo_dirA, 'pipeA'), (self.combo_dirB, 'pipeB')):
            try: c1, c2 = cross_axes_for_dir(combo.currentIndex())
            except ValueError: c1, c2 = 'Y', 'Z'
            for end, port in (('in', '入口'), ('out', '出口')):
                for key, axis in (('', c1), ('z_', c2)):
                    if (lbl := getattr(self, f'_lbl_{prefix}_{end}_{key}row', None)) is not None:
                        lbl.setText(f'{port} {axis.lower()}')

    def _inlet_wall(self, d):
        from tm1.data_types.validator import wall_for_dir
        return wall_for_dir(d, 'inlet')

    def _outlet_wall(self, d):
        from tm1.data_types.validator import wall_for_dir
        return wall_for_dir(d, 'outlet')

    def _fluid_config(self, which):
        from tm1.applications.gui.ui.shell.window_config import _read_partial_bc
        cfg = {'dir': self._dir_int(getattr(self, f'combo_dir{which}')),
               **{k: float(getattr(self, f'le_pipe{which}_{k}').text()) for k in ('in_ctr', 'in_w', 'out_ctr', 'out_w')}}
        bc = _read_partial_bc(self, which, is_3d=self.combo_dim.currentIndex() == 1)
        for k in ('in_z_ctr', 'in_z_w', 'out_z_ctr', 'out_z_w'):
            if (val := getattr(bc, k)) is not None: cfg[k] = val
        return cfg

    def _draw_layout(self):
        from tm1.applications.gui.ui.widgets.layout_drawer import draw_layout
        return draw_layout(self)

    def _preview_initial_geometry(self):
        if self.workbench.active_tab != 'layout' or self.page_stack.currentWidget() is self.quick_design: return
        fields = [self.le_L, self.le_H] + ([self.le_Lz] if self.combo_dim.currentIndex() == 1 else [])
        try: valid = all(math.isfinite(v := float(f.text())) and v > 0 for f in fields)
        except ValueError: valid = False
        if valid: self._draw_layout()
