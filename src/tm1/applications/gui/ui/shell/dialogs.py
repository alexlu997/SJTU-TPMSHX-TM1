from __future__ import annotations
import importlib
import os
from pathlib import Path
import platform
import sys
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout
from tm1._version import __version__
from tm1.applications.gui.ui.theme.theme import _btn_styles, get_theme
from tm1.run_control.provenance import SOURCE_ROOT, repository_revision

class ShellDialogs:
    SHORTCUT_ROWS: tuple[tuple[str, str], ...] = (
        ("命令面板", "Ctrl+K"), ("会话总览", "Ctrl+D"), ("坐标探针", "Ctrl+I"),
        ("算例计算", "Ctrl+1"), ("计算结果", "Ctrl+2"), ("优化设计", "Ctrl+3"),
        ("结果 2D·3D 切换", "Ctrl+4"), ("快速设计", "Ctrl+5"),
        ("收起 / 展开导航栏", "Ctrl+\\"), ("收起 / 展开检查器", "Ctrl+]"),
        ("专注当前画布", "F"), ("开始计算", "Ctrl+R"), ("重置参数", "Ctrl+Shift+R"),
        ("开始优化", "Ctrl+Enter"), ("切换页面", "Ctrl+↑ / Ctrl+↓"),
        ("切换流体 (A / B)", "Alt+1/2/3  ·  Alt+Shift+1/2/3"),
        ("切换界面密度", "[  /  ]"), ("浏览最近运行", "Alt+↑ / Alt+↓"),
        ("撤销输入编辑", "Ctrl+Z"), ("重做输入编辑", "Ctrl+Y"), ("快捷键列表", "Ctrl+?"),
    )

    def __init__(self, window) -> None:
        self.window, self.last_notice, self._active_toast = window, "", None

    def _in_quick_design(self) -> bool:
        stack = getattr(self.window, "page_stack", None)
        return stack is not None and stack.currentWidget() is self.window.quick_design

    def _recovery_dir(self):
        res = self.window.cache.get_result()
        rec = res.metadata.get("recovery") if res is not None else None
        return rec.get("directory") if isinstance(rec, dict) else None

    def _show_msg(self, title: str, text: str, icon=QMessageBox.Icon.Information, *, rich: bool = False) -> None:
        msg = QMessageBox(self.window); msg.setWindowTitle(title); msg.setIcon(icon)
        if rich: msg.setTextFormat(Qt.TextFormat.RichText)
        msg.setText(text); msg.setStandardButtons(QMessageBox.StandardButton.Ok); msg.exec()

    def show_text_dialog(self, title: str, text: str, *, size: tuple[int, int], copy_label: str,
                         copy_notice: str, copy_fn=None, styled_buttons: bool = False,
                         bg_key: str = "panel", border_key: str = "border", extra_css: str = "") -> None:
        t = get_theme()
        dlg = QDialog(self.window); dlg.setWindowTitle(title); dlg.resize(*size)
        if styled_buttons: dlg.setStyleSheet(f"QDialog{{background:{t['window']};}}")
        v = QVBoxLayout(dlg)
        edit = QPlainTextEdit(text); edit.setReadOnly(True)
        edit.setStyleSheet(f"QPlainTextEdit{{background:{t[bg_key]}; color:{t['fg']}; border:1px solid {t[border_key]}; font-family:{t['mono_family']}; {extra_css}}}")
        v.addWidget(edit, 1)
        row, btn_copy, btn_close = QHBoxLayout(), QPushButton(copy_label), QPushButton("关闭")
        if styled_buttons:
            st = _btn_styles(); btn_copy.setStyleSheet(st["tertiary"]); btn_close.setStyleSheet(st["secondary"])
        btn_copy.clicked.connect(lambda: (QApplication.clipboard().setText(copy_fn() if copy_fn else text),
                                          self.notify(copy_notice, kind="success", duration_ms=3000)))
        btn_close.clicked.connect(dlg.accept)
        row.addStretch(1); row.addWidget(btn_copy); row.addWidget(btn_close); v.addLayout(row)
        dlg.exec()

    def notify(self, message: str, *, kind: str = "info", duration_ms: int | None = None,
               copy_payload: str | None = None) -> None:
        text = str(message or "").strip()
        self.last_notice = text
        if not text: return
        if (prev := self._active_toast) is not None:
            try: prev.hide(); prev.deleteLater()
            except RuntimeError: pass
            self._active_toast = None
        if self.window is not None and (sb := self.window.statusBar()) is not None:
            sb.showMessage(text, duration_ms if duration_ms is not None else (5000 if kind in ("warn", "error") else 3000))

    def show_solve_log(self) -> None:
        text = self.window.single_run.last_log() or ""
        if not text.strip():
            QMessageBox.information(self.window, "计算日志", "尚未捕获求解日志，请先运行计算。"); return
        self.show_text_dialog("计算日志 — SIMPLE / 耦合求解输出", text, size=(820, 640), copy_label="全部复制",
                              copy_notice="已复制计算日志到剪贴板。", styled_buttons=True, extra_css="font-size:10pt; padding:8px;")

    def run_info_directory_scope(self) -> str:
        return "active_run" if (not self._in_quick_design() and self.window.workbench.active_tab == "layout" and not self.window.single_run.is_idle()) else "accepted_result"

    def resolve_output_directory(self, *, scope: str = "auto") -> Path | None:
        w = self.window
        if scope == "auto":
            in_qd, tab = self._in_quick_design(), w.workbench.active_tab
            scope = "optimization" if (not in_qd and tab == "pareto") else ("accepted_result" if (not in_qd and tab in ("temp", "pres", "vel", "3d")) else "single")
        candidates: list[object] = []
        if scope == "optimization":
            if (opt := getattr(w, "optimization", None)) is not None:
                candidates.extend((opt.active_directory, getattr(opt, "last_output_dir", None)))
        elif scope == "accepted_result": candidates.append(self._recovery_dir())
        elif scope in ("active_run", "single"):
            if not w.single_run.is_idle(): candidates.append(getattr(w.single_run, "active_directory", None))
            if scope == "single": candidates.append(self._recovery_dir())
        else:
            raise ValueError(f"Unknown output directory scope: {scope!r}")
        for raw in candidates:
            if raw and (path := Path(raw)).exists():
                return path if path.is_dir() else path.parent
        return None

    def open_output_folder(self, path: str | Path | None = None, *, scope: str = "auto") -> bool:
        folder = Path(path) if path is not None else self.resolve_output_directory(scope=scope)
        if folder is None or not folder.exists():
            QMessageBox.information(self.window, "运行目录", "当前还没有可用的运行输出目录。"); return False
        if folder.is_file(): folder = folder.parent
        ok = QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder.resolve())))
        if not ok: QMessageBox.warning(self.window, "无法打开目录", f"无法打开运行目录：{folder}")
        return ok

    def show_shortcuts(self) -> None:
        mono = get_theme()["mono_family"]
        edit_keys = {lbl: QKeySequence(k).toString(QKeySequence.SequenceFormat.NativeText)
                     for lbl, k in (("撤销输入编辑", QKeySequence.StandardKey.Undo), ("重做输入编辑", QKeySequence.StandardKey.Redo))}
        rows = "".join(f"<tr><td style='padding:4px 16px 4px 0;'>{lbl}</td><td style=\"padding:4px 0; font-family:{mono};\"><b>{edit_keys.get(lbl, key)}</b></td></tr>"
                       for lbl, key in self.SHORTCUT_ROWS)
        self._show_msg("快捷键列表", f"<h3 style='margin:0 0 8px 0;'>快捷键列表</h3><table style='border-collapse:collapse;'>{rows}</table>",
                       QMessageBox.Icon.NoIcon, rich=True)

    def show_about(self) -> None:
        def _ver(mod: str) -> str:
            try: return importlib.import_module(mod).__version__
            except Exception: return "?"
        lines = [f"<b>SJTU-TPMSHX</b> v{__version__}"]
        if (commit := (repository_revision(SOURCE_ROOT)["revision"] or "")[:7]): lines.append(f"Commit: <code>{commit}</code>")
        lines.extend([
            "", "上海交通大学 TPMS 换热器均质化求解与设计工具。",
            "2D/3D D-F + SIMPLE 求解器，支持 qLogNEHVI / qLogNParEGO / Sobol 连续场优化。", "",
            f"Python {sys.version.split()[0]} · {platform.system()} {platform.release()}",
            f"PySide6 {_ver('PySide6')} · NumPy {_ver('numpy')} · SciPy {_ver('scipy')} · Matplotlib {_ver('matplotlib')}", "",
            "Author: alexlu997 &lt;alexlu997@hotmail.com&gt;", "Repo: github.com/alexlu997/SJTU-TPMSHX-TM1",
        ])
        self._show_msg("关于 SJTU-TPMSHX", "<br>".join(lines), rich=True)

    def show_quick_tour(self) -> None:
        flag = self.window.case_files.store.base_dir / ".first_run_done"
        try:
            if os.path.exists(flag): os.remove(flag)
        except Exception: pass
        self.maybe_show_onboarding()

    def maybe_show_onboarding(self) -> None:
        flag = self.window.case_files.store.base_dir / ".first_run_done"
        if os.path.exists(flag): return
        if QApplication.instance().platformName() != "offscreen":
            self._show_msg("欢迎使用 SJTU-TPMSHX",
                "快速上手\n\n"
                "1. 右侧参数检查器 — 在“几何”“边界”“求解”三个页签填写算例参数，按 Ctrl+] 可收起或展开。\n"
                "2. 开始计算 — 点击右上角“开始计算”按钮或按 Ctrl+R；“优化设计”支持多工况连续场搜索与芯体减重。\n"
                "3. 计算结果 — 查看温度、速度和压力分布与三维视图，底部读数条显示关键指标与外推提示。\n\n"
                "左侧导航栏可切换页面、搜索命令（Ctrl+K）、载入或保存配置，以及调整主题、温度单位与减少动态效果。本提示只显示一次。")
        try:
            with open(flag, "w", encoding="utf-8") as fh: fh.write("1")
        except Exception: pass

    def install_dialog_theme(self) -> None:
        if (app := QApplication.instance()) is None: return
        t = get_theme()
        ss = (
            f"QMessageBox, QInputDialog{{background:{t['window']};}}"
            f"QMessageBox QLabel, QInputDialog QLabel{{color:{t['fg']}; background:transparent;}}"
            f"QInputDialog QLineEdit{{background:{t['popover']}; color:{t['fg']}; border:1px solid {t['inp_border']}; border-radius:6px; padding:4px 8px;}}"
            f"QInputDialog QComboBox, QInputDialog QSpinBox{{background:{t['popover']}; color:{t['fg']}; border:1px solid {t['inp_border']}; border-radius:6px; padding:3px 6px;}}"
            f"QMessageBox QPushButton, QInputDialog QPushButton{{background:transparent; color:{t['fg']}; border:1px solid {t['border_strong']}; border-radius:6px; padding:5px 16px; font-weight:600; min-width:72px;}}"
            f"QMessageBox QPushButton:hover, QInputDialog QPushButton:hover{{background:{t['hover']};}}"
        )
        if app.styleSheet() != ss: app.setStyleSheet(ss)
