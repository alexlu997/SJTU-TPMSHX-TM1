from __future__ import annotations
import csv
from datetime import datetime
import json
from pathlib import Path
import re
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox
from tm1._version import __version__
from tm1.applications.gui.ui.theme.ui_constants import TOAST_MS_MED, TOAST_MS_SHORT
from tm1.run_control.provenance import SOURCE_ROOT, repository_revision

_FIGURE_ITEMS = (
    ("温度", 'temp'), ("压力", 'pres'), ("速度", 'vel'), ("三维视图", '3d'),
    ("几何布局", 'layout'), ("Pareto / 优化", 'pareto'), ("优化尺寸/壁厚场", 'opt_field'), ("优化三维场", 'opt_3d'),
)
_NPZ_FIELDS = (
    ('Ta', 'Ta'), ('Tb', 'Tb'), ('Ts', 'Ts'), ('vmag', 'vmag_A'),
    ('ucA', 'ucA'), ('vcA', 'vcA'), ('wcA', 'wcA'), ('ucB', 'ucB'), ('vcB', 'vcB'), ('wcB', 'wcB'),
    ('vmag_A', 'vmag_A'), ('vmag_B', 'vmag_B'), ('P_fA', 'P_fA'), ('P_fB', 'P_fB'),
    ('L_mm', 'L_mm'), ('t_mm', 't_mm'), ('dx', 'dx'), ('dy', 'dy'), ('dz', 'dz'),
)

class ResultExport:
    def __init__(self, window): self.window = window

    def _canvas_map(self) -> dict[str, object]:
        w = self.window
        return {
            'temp': getattr(w, 'canvas_temp', None), 'pres': getattr(w, 'canvas_pres', None),
            'vel': getattr(w, 'canvas_vel', None), '3d': getattr(w, 'canvas_3d', None),
            'layout': getattr(w, 'canvas_layout', None), 'pareto': w.optimization.pareto_canvas,
            'opt_field': w.optimization.field_canvas, 'opt_3d': w.optimization.volume_panel,
        }

    def export_results(self):
        from tm1.file_io.file_set import staged_files
        w = self.window
        res_3d, res_2d = w.cache.get_result('3d'), w.cache.get_result('2d')
        if res_2d is None and res_3d is None:
            QMessageBox.information(w, "暂无结果", "请先运行计算以生成可导出的结果。"); return
        result, mode = (res_3d, '3d') if res_3d is not None else (res_2d, '2d')
        path, _ = QFileDialog.getSaveFileName(w, "导出计算结果", "results.csv", "CSV 文件 (*.csv);;所有文件 (*)")
        if not path: return
        try:
            if (rf_path := w.cache.result_file(mode)) is not None:
                from tm1.applications.gui.controllers.result_field_loader import load_all_saved_display_fields
                rf = {**result.fields, **load_all_saved_display_fields(rf_path, mode=mode, expected_result_id=w.cache.source_result_id(mode))}
            else:
                rf = result.fields
            diag = result.diagnostics or {}
            status = {
                'converged': result.converged, 'envelope_valid': diag.get('envelope_valid'),
                'outer_converged': (diag.get('convergence_detail') or {}).get('outer_converged'),
                'metadata': result.metadata, 'warnings': result.warnings, 'extrap_reasons': result.extrap_reasons,
            }
            rows = [[f"Q [{'W' if res_3d is not None else 'W/m'}]", f"{result.Q_W:.4f}"],
                    ["dP_A [Pa]", f"{result.dP_A_Pa:.2f}"], ["dP_B [Pa]", f"{result.dP_B_Pa:.2f}"]]
            if res_3d is not None:
                rows.extend([["T_inA [K]", f"{res_3d.props.get('T_in_A_K', 0) or 0:.2f}"],
                             ["u_A [m/s]", f"{res_3d.props.get('u_A_in_mps', 0) or 0:.4f}"]])
            if (Ta := rf.get('Ta')) is not None:
                rows.extend([["Ta_min [K]", f"{float(Ta.min()):.2f}"], ["Ta_max [K]", f"{float(Ta.max()):.2f}"],
                             ["Grid Nx", str(Ta.shape[0])], ["Grid Ny", str(Ta.shape[1])]])
                if res_3d is not None: rows.append(["Grid Nz", str(Ta.shape[2])])
            dims = (("Lx [m]", 'Lx'), ("Ly [m]", 'Ly'), ("Lz [m]", 'Lz')) if res_3d is not None else (("Lx [m]", 'L'), ("Ly [m]", 'H'))
            rows.extend([lbl, f"{rf.get(k, 0) or 0:.6f}"] for lbl, k in dims)
            status = {k: ('unknown' if v is None else json.dumps(v, ensure_ascii=False)) for k, v in status.items()}
            rows.extend(status.items())
            path, npz_path = Path(path), Path(path).with_name(Path(path).stem + '_fields.npz')
            if res_3d is not None:
                save_dict = {**status, **{nk: v for nk, src in _NPZ_FIELDS if (v := rf.get(src)) is not None}}
                if (p_fa := rf.get('P_fA')) is not None: save_dict['P_kPa'] = p_fa / 1000.0
            with staged_files([path, npz_path] if res_3d is not None else [path], remove=() if res_3d is not None else (npz_path,)) as stage:
                with (stage / path.name).open('w', newline='', encoding='utf-8') as f:
                    wr = csv.writer(f); wr.writerow(["Parameter", "Value"]); wr.writerows(rows)
                if res_3d is not None:
                    import numpy as np_exp
                    np_exp.savez_compressed(stage / npz_path.name, **save_dict)
            w.dialogs.notify(f"已导出：{path}", kind="success", duration_ms=TOAST_MS_MED)
        except Exception as e:
            w.dialogs.notify(f"导出失败：{path}", kind="error", duration_ms=TOAST_MS_MED)
            QMessageBox.critical(w, "导出失败", str(e))

    def single_3d_ready(self) -> bool:
        p = getattr(self.window, 'canvas_3d', None)
        return bool(self.window.workbench.volume_ready and p is not None and getattr(p, 'plotter', None) is not None and getattr(p, '_volume_actor', None) is not None)

    def _ready_tabs(self) -> set[str]:
        w = self.window; avail = set(w.cache.get_drawn_tabs())
        for k, fn in (('3d', self.single_3d_ready), ('pareto', w.optimization.pareto_ready),
                      ('opt_field', w.optimization.field_ready), ('opt_3d', w.optimization.volume_ready)):
            avail.add(k) if fn() else avail.discard(k)
        if w.cache.get_result('2d') is not None or w.cache.get_result('3d') is not None:
            avail.update(('temp', 'pres', 'vel'))
        return avail

    def available_figure_entries(self) -> list[tuple[str, str]]:
        avail = self._ready_tabs()
        return [(name, key) for name, key in _FIGURE_ITEMS if key in avail]

    def _active_copy_target(self) -> tuple[str, object, bool]:
        w = self.window
        tab = w.workbench.resolve_2d_view_card() if w.workbench.active_tab == '2d_view' else w.workbench.active_tab
        if tab == 'pareto':
            cur = w.optimization.result_tabs.currentWidget()
            tab = 'opt_field' if cur is w.optimization.field_canvas else ('opt_3d' if cur is w.optimization.volume_host else 'pareto')
        canvas = self._canvas_map().get(tab)
        return tab, canvas, bool(canvas is not None and tab in self._ready_tabs())

    def can_copy_current_figure(self) -> bool: return self._active_copy_target()[2]

    def refresh_export_button(self):
        w = self.window
        has_res, has_fig, can_copy = w.cache.has_any_results(), bool(self.available_figure_entries()), self.can_copy_current_figure()
        for attr, en in (('btn_export', has_res or has_fig), ('_act_export_results', has_res),
                         ('_act_export_figure', has_fig), ('_btn_drawer_export_figure', has_fig), ('_act_copy_figure', can_copy)):
            if (ctrl := getattr(w, attr, None)) is not None: ctrl.setEnabled(en)

    def copy_figure_clipboard(self):
        w = self.window
        tab, canvas, ready = self._active_copy_target()
        if tab in ('temp', 'pres', 'vel') and ready:
            from tm1.applications.gui.ui.plotting.plot_2d_results import ensure_result_plot
            if not ensure_result_plot(w, tab): return
            ready = tab in w.cache.get_drawn_tabs()
        if canvas is None or not ready:
            w.dialogs.notify("当前无可复制的图像 — 请先计算或预览。", kind="warn", duration_ms=TOAST_MS_SHORT); return
        from PySide6.QtGui import QGuiApplication
        if tab in ('3d', 'opt_3d'):
            try: image = canvas.capture_image()
            except Exception as e: QMessageBox.warning(w, "复制失败", str(e)); return
        else:
            image = canvas.grab().toImage()
        QGuiApplication.clipboard().setImage(image)
        w.dialogs.notify(f"已复制 {tab} 图像到剪贴板。", kind="success", duration_ms=TOAST_MS_SHORT)

    def export_figure(self):
        w = self.window
        if not (entries := self.available_figure_entries()):
            w.dialogs.notify("当前没有可导出的图像。", kind="warn", duration_ms=TOAST_MS_SHORT); return
        items, keys = [n for n, _ in entries], [k for _, k in entries]
        choice, ok = QInputDialog.getItem(w, "导出图像", "选择要导出的图像：", items, 0, False)
        if not ok: return
        key = keys[items.index(choice)]; canvas = self._canvas_map()[key]
        if key in ('3d', 'opt_3d'):
            path, _ = QFileDialog.getSaveFileName(
                w, "保存三维视图为 PNG", f"volume_{canvas._field}_{canvas._scale_mode}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.png", "PNG 图像 (*.png)")
            if not path: return
            try:
                image = canvas.capture_image()
                if image.isNull() or not image.save(path, "PNG"): raise RuntimeError(f"无法将三维图像保存到 {path}")
            except Exception as e: QMessageBox.warning(w, "导出失败", str(e)); return
            w.dialogs.notify(f"已导出：{path}", kind="success", duration_ms=TOAST_MS_MED); return

        dpi_choice, ok2 = QInputDialog.getItem(w, "分辨率", "输出分辨率（DPI）：", ["150（屏幕）", "300（打印）", "450（论文）", "600（海报）"], 1, False)
        if not ok2 or (m_dpi := re.match(r"\s*(\d+)", str(dpi_choice))) is None: return
        dpi = int(m_dpi.group(1))
        path, _ = QFileDialog.getSaveFileName(w, "导出图像", f"SJTU-TPMSHX_{key}_{dpi}dpi.png",
                                              "PNG 图像 (*.png);;SVG 矢量图 (*.svg);;PDF 文档 (*.pdf);;所有文件 (*)")
        if not path: return
        try:
            if key in ('temp', 'pres', 'vel'):
                from tm1.applications.gui.ui.plotting.plot_2d_results import ensure_result_plot
                if not ensure_result_plot(w, key): raise RuntimeError("当前字段绘图失败，未导出图像。")
            meta = {'Title': f"SJTU-TPMSHX {key}", 'Author': 'alexlu997', 'Software': f"SJTU-TPMSHX v{__version__}",
                    'CreationDate': datetime.now().isoformat(timespec='seconds'), 'Source': 'https://github.com/alexlu997/SJTU-TPMSHX-TM1'}
            if (commit := (repository_revision(SOURCE_ROOT)['revision'] or '')[:7]): meta['Keywords'] = f"commit={commit}"
            preset = w.case_files.active_preset_name
            if key in ('temp', 'pres', 'vel'):
                res = w.cache.get_result('3d') or w.cache.get_result('2d')
                preset = res.metadata.get('run_provenance', {}).get('preset_source') if res is not None else None
            if preset and key not in ('pareto', 'opt_field'): meta['Subject'] = f"Preset: {preset}"
            ext = path.lower().rsplit('.', 1)[-1] if '.' in path else 'png'
            kw = dict(dpi=dpi, bbox_inches='tight', facecolor=canvas.fig.get_facecolor(), **({'metadata': meta} if ext in ('png', 'pdf') else {}))
            from tm1.applications.gui.ui.theme.typography import publication_export_fonts
            with publication_export_fonts(canvas.fig): canvas.fig.savefig(path, **kw)
            canvas.draw_idle()
            w.dialogs.notify(f"已导出 {dpi} DPI 图像：{path}", kind="success", duration_ms=6000)
        except Exception as e:
            QMessageBox.warning(w, "导出失败", str(e))
