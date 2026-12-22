from __future__ import annotations
from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path
from time import perf_counter
import traceback
from tm1.applications.gui.ui.theme.fmt import claim_reasons, recorded_elapsed_s
from tm1.applications.gui.ui.theme.ui_constants import TOAST_MS_SHORT
from tm1.postprocess.claims import claim_fields

class FieldResults:
    def __init__(self, window):
        self.window = window

    def _refresh_detached_canvases(self):
        from tm1.applications.gui.ui.plotting.plot_2d_results import ensure_result_plot
        for key, dlg in self.window.workbench.detached_canvases.items():
            if key in ('temp', 'pres', 'vel') and dlg.isVisible(): ensure_result_plot(self.window, key)

    def finalize_plots(self):
        from tm1.applications.gui.ui.plotting.plot_2d_results import finalize_plots
        w = self.window; w.setUpdatesEnabled(False)
        try:
            out = finalize_plots(w); self._refresh_detached_canvases()
        finally:
            w.setUpdatesEnabled(True)
        return out

    def publish(self, result, *, result_file=None, source_result_id=None, available_fields=()):
        w = self.window
        if not getattr(result, 'converged', True):
            nc = "求解未收敛 — Q/ΔP 来自未收敛场，仅供参考（请查看诊断，核对工况、网格与迭代预算后重算）。"
            if nc not in result.warnings: result.warnings.insert(0, nc)
        wb = w.workbench
        wb.volume_ready = wb.volume_error = wb.rendered_slices = False
        wb.requested_3d_result = wb.requested_3d_action = None
        if (panel := getattr(w, 'canvas_3d', None)) is not None and hasattr(panel, 'hide'): panel.hide()
        published = replace(
            result, fields=dict(result.fields), coeffs=dict(result.coeffs), residuals=dict(result.residuals),
            zones=deepcopy(result.zones), metadata=deepcopy(result.metadata),
            warnings=list(result.warnings), extrap_reasons=list(result.extrap_reasons),
            diagnostics={**result.diagnostics,
                         'envelope_warnings': list(result.diagnostics.get('envelope_warnings') or ()),
                         'convergence_detail': dict(result.diagnostics.get('convergence_detail') or {})},
        )
        w.cache.set_result(result.diagnostics.get('mode', '2d'), published, result_file=result_file,
                           source_result_id=source_result_id, available_fields=available_fields)
        from tm1.applications.gui.ui.builders.sidebar import clear_sample_points
        clear_sample_points(w)

    def open_result_file(self, path=None) -> bool:
        from PySide6.QtWidgets import QFileDialog, QMessageBox
        from tm1.applications.gui.controllers.result_field_loader import build_saved_compute_result
        w = self.window
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                w, '打开已保存结果', str(w.case_files.store.base_dir / 'runs'), 'Saved result (results.h5);;HDF5 (*.h5)')
        if not path: return False
        rpath = Path(path).resolve()
        try: mode, result, src_id, avail = build_saved_compute_result(rpath)
        except (OSError, ValueError, KeyError, TypeError) as err:
            QMessageBox.warning(w, '无法打开结果', str(err)); return False
        self.publish(result, result_file=rpath, source_result_id=src_id, available_fields=avail)
        ok = self.render(mode)
        self.refresh_summary(); w.workbench.update_tab_visibility(); w.result_export.refresh_export_button()
        if ok: w.dialogs.notify(f'已打开结果：{rpath.name}', kind='info', duration_ms=5000)
        return ok

    def summary(self):
        if (r := self.window.cache.get_result()) is None: return {}
        mode = r.diagnostics.get('mode', '2d')
        return {
            'mode': mode, 'converged': bool(getattr(r, 'converged', True)),
            'claims': claim_fields('run', r.metadata.get('qualification'), applicability_evidence=r.metadata.get('applicability_evidence')),
            'Q_W': r.Q_W, 'Q_unit': r.metadata.get('units', {}).get('Q', 'W' if mode == '3d' else 'W/m'),
            'T_out_A_K': r.T_out_A_K, 'T_out_B_K': r.T_out_B_K, 'timings_s': r.metadata.get('timings_s', {}),
            'dP_A': r.dP_A_Pa, 'dP_B': r.dP_B_Pa, 'Q_A': r.residuals.get('Q_A'), 'Q_B': r.residuals.get('Q_B'),
            'Q_net': r.residuals.get('Q_net'), 'closure_rel': r.residuals.get('energy_imbalance_rel'),
            'closure_basis': '主网格两侧有符号焓流', 'Q_definition': r.metadata.get('metric_definitions', {}).get('Q', {}),
            'envelope_valid': r.diagnostics.get('envelope_valid'),
            'envelope_warnings': list(r.diagnostics.get('envelope_warnings', []) or []),
            'extrap': list(r.extrap_reasons), 'warnings': list(r.warnings),
            'iters': {'iter_outer': (r.diagnostics.get('convergence_detail') or {}).get('outer_iters'),
                      **{k: r.diagnostics.get(k) for k in ('iter_simple_A', 'iter_simple_B')}},
            'wall_s': r.diagnostics.get('wall_time_s'),
            'coeffs': {k: r.coeffs.get(k) for k in ('K_ffA', 'K_ffB', 'K_ss', 'h_vA', 'h_vB')},
        }

    def refresh_summary(self):
        from tm1.applications.gui.ui.builders.sidebar import refresh_result_sidebar, update_result_sidebar_visibility
        refresh_result_sidebar(self.window); update_result_sidebar_visibility(self.window)

    def diagnostic_text(self):
        if not (d := self.summary()): return ''
        _f = lambda v, fmt="{:.4g}": fmt.format(v) if isinstance(v, (int, float)) and v == v else '—'
        rel, env, it, co, qu = d.get('closure_rel'), d.get('envelope_valid'), d.get('iters') or {}, d.get('coeffs') or {}, d.get('Q_unit', '?')
        lines = [
            f"SJTU-TPMSHX 诊断摘要 ({d.get('mode', '2d').upper()})",
            f"Q = {_f(d.get('Q_W'))} {qu} · ΔP_A = {_f(d.get('dP_A'))} Pa · ΔP_B = {_f(d.get('dP_B'))} Pa",
            "换热量口径：主网格 A 侧边界焓流绝对值；两侧焓流以放热为正。",
            f"两侧焓流: Q_A = {_f(d.get('Q_A'))} {qu} · Q_B = {_f(d.get('Q_B'))} {qu}",
            f"能量闭合（{d.get('closure_basis', '两侧焓流')}） = {_f(abs(rel) * 100 if isinstance(rel, (int, float)) and rel == rel else None, '{:.2f}')} %",
            f"收敛: {'是' if d.get('converged', True) else '否（结果仅供参考）'} · 包络: {'有效' if env else ('失效' if env is not None else '—')} · 外推 {len(d.get('extrap') or [])} 项",
            f"迭代: 外循环 {_f(it.get('iter_outer'), '{:.0f}')} · SIMPLE A/B {_f(it.get('iter_simple_A'), '{:.0f}')}/{_f(it.get('iter_simple_B'), '{:.0f}')} · 耗时 {_f(d.get('wall_s'), '{:.1f}')} s",
            f"闭合系数: K_ffA={_f(co.get('K_ffA'))} K_ffB={_f(co.get('K_ffB'))} h_vA={_f(co.get('h_vA'))} h_vB={_f(co.get('h_vB'))}",
        ]
        claims = d['claims']; design, gates = claims['design'], claims['design']['gates']
        lines.append('设计资格：' + {'eligible': '合格', 'rejected': '不合格', 'unverified': '未核实'}[design['status']] + '；实验与桌面验收另行记录。')
        lines.extend('原因：' + r for r in claim_reasons(claims))
        for name, label in (('physical', '物理台账'), ('applicability', '适用范围'), ('model_scope', '模型适用性')):
            p = gates[name]
            st = '通过（裕度内外推）' if (name == 'applicability' and p is True and claims['extrapolated']) else ('通过' if p is True else ('未通过' if p is False else '未核实'))
            lines.append(f'{label}：{st}')
        if (co2 := self.window.cache.get_result().metadata.get('co2')):
            lines.append(f"CO₂ 侧 {'/'.join(co2['sides'])}：单相 HEOS；固定阻力 ×{co2['pressure_multiplier']:g}、Nu ×{co2['nu_multiplier']:g}（含下限）；两侧共用 CO₂ CFD 几何。")
        if (timings := d.get('timings_s')):
            lines.append("阶段耗时：" + " · ".join(
                f"{lbl} {_f(timings.get(k), '{:.3f}')} s"
                for k, lbl in (('prepare', '准备'), ('solve', '求解'), ('postprocess', '后处理'), ('display', '显示'), ('volume_display', '三维加载')) if k in timings))
        lines.extend(f"⚠ {w}" for w in (d.get('warnings') or []) + (d.get('envelope_warnings') or []))
        lines.extend(f"⚠ 外推: {e}" for e in d.get('extrap') or [])
        return "\n".join(lines)

    def show_diag_dialog(self):
        if not (txt := self.diagnostic_text()):
            self.window.dialogs.notify("暂无诊断数据 — 请先计算。", kind="info", duration_ms=TOAST_MS_SHORT); return
        self.window.dialogs.show_text_dialog(
            "诊断详情", txt, size=(560, 420), copy_label="复制诊断摘要", copy_notice="诊断摘要已复制。",
            copy_fn=self.diagnostic_text, bg_key="card_bg", border_key="card_border", extra_css="border-radius:6px; font-size:9pt;",
        )

    def render(self, mode):
        w = self.window
        if mode == '3d':
            from tm1.applications.gui.ui.plotting.plot_2d_results import ensure_result_plot
            field = w.workbench.resolve_2d_view_card()
            ok = ensure_result_plot(w, field)
            w.workbench.rendered_slices = ok; w.workbench.update_tab_visibility()
            if ok:
                w.workbench.switch_tab(field, foreground=False)
                w.dialogs.notify('场图已显示；首次选择三维时加载体视图。', kind='info', duration_ms=6000)
            self._refresh_detached_canvases()
            if (det := w.workbench.detached_volume) is not None and det.isVisible():
                from PySide6.QtCore import QTimer
                QTimer.singleShot(0, w, lambda: w.workbench.request_3d_view(lambda: None, background=True))
            return ok
        ok = True
        try: self.finalize_plots()
        except Exception as fe:
            ok = False; traceback.print_exc()
            w.dialogs.notify(f"二维场图绘制失败：{fe!r} — 其余可用结果仍可查看与导出。", kind="error", duration_ms=8000)
        w.workbench.update_tab_visibility(); w.workbench.switch_tab('temp', foreground=False)
        if ok:
            from tm1.applications.gui.ui.widgets.layout_drawer import refresh_last_2d_thumbnail
            refresh_last_2d_thumbnail(w)
        return ok

    def present(self, result, *, mode, provenance, elapsed, result_file, source_result_id, available_fields):
        w, started, published, ok = self.window, perf_counter(), False, False
        try:
            if provenance is not None:
                axes = ('dx', 'dy', 'dz') if mode == '3d' else ('dx_arr', 'dy_arr')
                rec = deepcopy(provenance)
                if not rec.get('actual_grid'):
                    rec['actual_grid'] = [len(result.fields[k]) if result.fields.get(k) is not None else '?' for k in axes]
                result.metadata['run_provenance'] = rec
            self.publish(result, result_file=result_file, source_result_id=source_result_id, available_fields=available_fields)
            published = True
            if provenance is None or not provenance.get('resumed_from'):
                for side, inlet in result.metadata.get('inlet_inputs', {}).items():
                    if inlet['mass_flow_kg_s'] is not None: getattr(w, 'le_u' + side).setText(format(inlet['u_mps'], '.17g'))
            ok = self.render(mode)
        except Exception as exc:
            traceback.print_exc()
            w.dialogs.notify(f"结果{'显示' if published else '发布'}失败：{exc}", kind="error", duration_ms=10000)
        if published:
            disp_s = perf_counter() - started
            pub = w.cache.get_result(); pub.metadata.setdefault('timings_s', {})['display'] = disp_s
            if not ok:
                for f in ('temp', 'pres', 'vel'):
                    if (cv := getattr(w, f'canvas_{f}', None)) is not None and not w.cache.is_drawn(f):
                        cv.fig.clear(); cv._hover_data = None; cv.draw_idle()
            solve_s = recorded_elapsed_s(pub)
            total_s = float(elapsed) + disp_s if isinstance(elapsed, (int, float)) and math.isfinite(elapsed) else None
            w._last_elapsed_s, w._last_total_elapsed_s = solve_s, total_s
            self.refresh_summary()
            if w.single_run.is_idle() and hasattr(w, '_run_status_card'):
                kind = 'unconverged' if getattr(pub, 'converged', True) is False else ('warning' if (pub.warnings or pub.extrap_reasons) else 'success')
                c_el, c_lbl = (solve_s, '求解耗时') if isinstance(solve_s, (int, float)) else ((total_s, '端到端') if isinstance(total_s, (int, float)) else (None, ''))
                w._run_status_card.finish(kind, c_el, message='', log_available=bool(w.single_run.last_log().strip()), elapsed_label=c_lbl)
            w.workbench.update_tab_visibility(); w.result_export.refresh_export_button()
        return ok
